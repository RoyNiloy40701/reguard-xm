"""EXPLORATORY DIAGNOSTIC for E4 (post-test; no new hypothesis; the confirmatory design is not changed).

Re-runs the E4 backtests with exactly the confirmatory code and settings, and records what the confirmatory run did
not save:
  * at every rebalance of every governed portfolio: the threshold q_t, the projection status, the solvers tried and
    their status, whether the turnover limit was relaxed, whether the portfolio was forced to cash, and the value of
    the risk-budget constraint (-w'mu + q*sigma) before and after the projection, with any violation;
  * every day: score, threshold used, exceedance indicator and the ACI level alpha_t (reconstructed from the update);
  * a reproduction check of the net returns against the saved confirmatory daily series.
Optionally (default on) it also evaluates an EXPLORATORY volatility-targeting baseline: each proposer's ungoverned
weights are scaled by min(1, target / predicted annual volatility) at every rebalance (rest in T-bills), with the same
costs and rebalancing. The target is calibrated on the DEVELOPMENT period only, per proposer, so that its average cash
share equals the governed portfolio's development cash share; it is then applied unchanged to the test period.

Usage (from code/):
    python scripts/run_e4_diagnostics.py dev                       # development 2018-2021, no test access (run first)
    set REGUARD_UNLOCK_TEST=1
    python scripts/run_e4_diagnostics.py test                      # ONE logged test access, reason cites the plan hash
Options: --no-ppo (skip PPO), --no-voltarget (skip the baseline).
Output: results/e4_diagnostics/ or results/test_e4_diagnostics/ {rebalance_log.csv, daily_log.csv, summary.md,
        voltarget.csv, vol_targets.csv (dev), handoff zip}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import run_e4  # noqa: E402
from reguard.data import store  # noqa: E402
from reguard.portfolio import backtest as BT  # noqa: E402
from reguard.portfolio import governance as G  # noqa: E402
from reguard.portfolio import metrics as PM  # noqa: E402
from reguard.portfolio.data import Market  # noqa: E402
from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT, RESULTS_ROOT, Tee, make_zip, step_dir, write_env_info  # noqa: E402

PLAN_HASH = "a4fd692275cf481af1bf30b45714c14fc6cd6418c8a6497d4c86166ea757e184"
REASON = ("Exploratory diagnostic after the confirmatory test (no new hypothesis): E4 governance threshold and solver "
          f"logging, volatility-targeting baseline; frozen analysis plan sha256={PLAN_HASH[:12]}")
INTERIM = PROJECT_ROOT / "data" / "interim"
PERIODS = {"dev": {"eval": ("2018-01-01", "2021-12-31"), "pool": ("2008-01-01", "2017-12-31"), "cache": "e4", "saved": "e4"},
           "test": {"eval": ("2022-01-01", "2026-11-23"), "pool": ("2008-01-01", "2021-12-31"), "cache": "test_e4",
                    "saved": "test_e4"}}

REC: dict = {"proposer": None, "t": None, "dates": None, "rows": [], "solver": []}


# ---------------------------------------------------------------- instrumentation (no change in behaviour)
_orig_project = G.project


def logged_project(w_prop, w_prev, mu, Sigma, q, avail, w_max, tau, b_max):
    REC["solver"] = []
    w, info = _orig_project(w_prop, w_prev, mu, Sigma, q, avail, w_max, tau, b_max)
    ok = avail & np.isfinite(mu)
    b_prop = b_fin = np.nan
    if ok.any() and np.isfinite(q):
        L = G._chol(Sigma[np.ix_(ok, ok)])
        b_prop = float(G._budget(np.where(ok, w_prop, 0.0)[ok], mu[ok], L, q))
        b_fin = float(G._budget(w[ok], mu[ok], L, q))
    to = float(np.abs(w - w_prev).sum())
    REC["rows"].append({
        "proposer": REC["proposer"], "date": REC["dates"][REC["t"]], "q": q, "q_negative": bool(np.isfinite(q) and q < 0),
        "q_infinite": bool(not np.isfinite(q)), "status": info["status"], "relaxed_turnover": info["relaxed_turnover"],
        "cash_forced": info["cash_forced"], "modified": info["modified"], "solvers": ";".join(REC["solver"]) or "none",
        "budget_proposed": b_prop, "budget_final": b_fin, "b_max": b_max,
        "budget_violation": max(0.0, b_fin - b_max) if np.isfinite(b_fin) else np.nan,
        "budget_binding": bool(np.isfinite(b_prop) and b_prop > b_max), "invested": float(w.sum()),
        "max_weight": float(w.max()) if len(w) else 0.0, "turnover": to, "tau": tau,
        "turnover_excess": max(0.0, to - tau)})
    return w, info


BT.project = logged_project
try:
    import cvxpy as cp
    _orig_solve = cp.Problem.solve

    def _logged_solve(self, *a, **k):
        try:
            r = _orig_solve(self, *a, **k)
            REC["solver"].append(f"{k.get('solver')}:{self.status}")
            return r
        except Exception as e:  # noqa: BLE001
            REC["solver"].append(f"{k.get('solver')}:error:{type(e).__name__}")
            raise
    cp.Problem.solve = _logged_solve
except ImportError:
    pass


def tracked(name, fn):
    def f(t, w, mu, S, av):
        REC["proposer"], REC["t"] = name, t
        return fn(t, w, mu, S, av)
    return f


def vol_scaled(fn, target):
    def f(t, w, mu, S, av):
        x = fn(t, w, mu, S, av)
        s = float(np.sqrt(max(x @ S @ x, 0.0)) * np.sqrt(252))
        return x * (min(1.0, target / s) if s > 0 else 1.0)
    return f


def alpha_path(bt, a0, gamma, alpha):
    a, out = a0, []
    for e in bt["err"].to_numpy(float):
        out.append(a)
        if np.isfinite(e):
            a = a + gamma * (alpha - e)
    return np.array(out)


def ensemble(series_list):
    base = series_list[0].copy()
    for c in ("net", "gross", "cash", "traded"):
        base[c] = np.mean([s[c].to_numpy(float) for s in series_list], axis=0)
    return base


def run_set(mkt, fns, ea, eb, mu20, cfg, pool, governed):
    return {n: BT.run_backtest(mkt, ea, eb, f, mu20, cfg, governed=governed, pool=pool) for n, f in fns.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("period", choices=["dev", "test"])
    ap.add_argument("--no-ppo", action="store_true")
    ap.add_argument("--no-voltarget", action="store_true")
    a = ap.parse_args()
    P = PERIODS[a.period]
    d = step_dir("e4_diagnostics" if a.period == "dev" else "test_e4_diagnostics")
    sys.stdout = Tee(d / "log.txt")
    write_env_info(d, seed=0)
    T0 = time.time()
    print(f"EXPLORATORY E4 diagnostic, period {a.period}: eval {P['eval']}, governance pool {P['pool']}")
    with open(CODE_ROOT / "configs" / "experiment" / "e4.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["periods"]["eval"], cfg["periods"]["pool"] = list(P["eval"]), list(P["pool"])
    panel = store.load_panel(cfg["panel"]) if a.period == "dev" else store.full_panel(cfg["panel"], REASON)
    mkt = Market(panel, cfg["min_history"])
    REC["dates"] = mkt.dates
    cache = INTERIM / P["cache"]
    fc = store.read_table(cache, "forecasts")                       # cached by the confirmatory run; not refitted
    mu20 = fc.pivot(index="date", columns="asset", values="mu20")
    props = run_e4.classical(mkt, cfg)
    pool = BT.reference_pool(mkt, mu20, cfg, props["equal_weight"])
    print(f"  governance pool: {len(pool.v)} reference scores")
    run_e4.CACHE = cache
    ppo = {} if a.no_ppo else run_e4.ppo_models(mkt, cfg, print)
    fns = {n: tracked(n, f) for n, f in {**props, **ppo}.items()}
    ea, eb = P["eval"]
    g = cfg["governance"]

    gov = run_set(mkt, fns, ea, eb, mu20, cfg, pool, True)
    ung = run_set(mkt, fns, ea, eb, mu20, cfg, pool, False)
    seeds = [k for k in ppo]
    if seeds:
        gov["ppo_ensemble"], ung["ppo_ensemble"] = ensemble([gov[s] for s in seeds]), ensemble([ung[s] for s in seeds])
    rb = pd.DataFrame(REC["rows"])
    rb.to_csv(d / "rebalance_log.csv", index=False)
    daily = []
    for n, bt in gov.items():
        if n == "ppo_ensemble":
            continue
        daily.append(bt[["date", "score", "q_used", "err", "cash", "net"]].assign(
            proposer=n, alpha_t=alpha_path(bt, g["alpha"], g["gamma"], g["alpha"])))
    D = pd.concat(daily, ignore_index=True)
    D.to_csv(d / "daily_log.csv", index=False)

    # reproduction check against the saved confirmatory series
    saved = RESULTS_ROOT / P["saved"] / "daily_series.csv"
    repro = "saved daily_series.csv not found"
    if saved.exists():
        S = pd.read_csv(saved, parse_dates=["date"])
        diffs = []
        for (n, gv), s in S.groupby(["proposer", "governed"]):
            src = (gov if gv else ung).get(n)
            if src is not None:
                m = s.set_index("date")["net"].align(src.set_index("date")["net"], join="inner")
                diffs.append(float(np.max(np.abs(m[0] - m[1]))))
        repro = f"max |net return difference| vs saved series over {len(diffs)} series = {max(diffs):.2e}"
    print("  reproduction:", repro)

    # summaries
    q = rb["q"].replace([np.inf, -np.inf], np.nan)
    L = [f"# E4 diagnostic ({a.period}; EXPLORATORY, no design change)", "", f"Reproduction: {repro}.", "",
         "## Threshold q_t at rebalances (governed portfolios, all proposers incl. PPO seeds)", "",
         f"rebalances: {len(rb)}; q min {q.min():.3f}, 1% {q.quantile(.01):.3f}, median {q.median():.3f}, "
         f"99% {q.quantile(.99):.3f}, max {q.max():.3f}; negative q: {int(rb['q_negative'].sum())}; "
         f"infinite q: {int(rb['q_infinite'].sum())}", "",
         f"alpha_t (daily, all governed): min {D['alpha_t'].min():.4f}, max {D['alpha_t'].max():.4f}", "",
         "## Projection outcomes", "",
         "| proposer | rebalances | budget binding | modified | turnover relaxed | forced to cash | solver errors/non-optimal | max budget violation | max turnover excess |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rb.groupby("proposer"):
        bad = r["solvers"].str.contains("error|infeasible|unbounded|inaccurate", regex=True).sum()
        L.append(f"| {n} | {len(r)} | {int(r['budget_binding'].sum())} | {int(r['modified'].sum())} | "
                 f"{int(r['relaxed_turnover'].sum())} | {int(r['cash_forced'].sum())} | {int(bad)} | "
                 f"{np.nanmax(r['budget_violation']):.2e} | {r['turnover_excess'].max():.2e} |")
    L += ["", "Status counts: " + ", ".join(f"{k} {v}" for k, v in rb["status"].value_counts().items()),
          "Solver outcomes: " + ", ".join(f"{k} {v}" for k, v in
                                          rb["solvers"].str.split(";").explode().value_counts().items()), "",
          "## Daily exceedance of the governed portfolios (score > q_t)", "",
          "| proposer | days with score | exceedance rate |", "|---|---|---|"]
    for n, r in D.groupby("proposer"):
        e = r["err"].dropna()
        L.append(f"| {n} | {len(e)} | {e.mean():.4f} |")

    # exploratory volatility-targeting baseline
    if not a.no_voltarget:
        tgt_file = RESULTS_ROOT / "e4_diagnostics" / "vol_targets.csv"
        base_fns = {**props, **ppo}
        names = list(props) + (["ppo_ensemble"] if seeds else [])

        def vt_run(n, tv):
            if n == "ppo_ensemble":
                return ensemble([BT.run_backtest(mkt, ea, eb, vol_scaled(ppo[s], tv), mu20, cfg, False, pool) for s in seeds])
            return BT.run_backtest(mkt, ea, eb, vol_scaled(base_fns[n], tv), mu20, cfg, False, pool)

        if a.period == "dev":
            tg = []
            for n in names:
                goal = float(gov[n]["cash"].mean())
                lo, hi = 0.02, 0.60                                    # annual volatility targets
                for _ in range(10):                                    # bisection: cash share falls as target rises
                    mid = 0.5 * (lo + hi)
                    c = float(vt_run(n, mid)["cash"].mean())
                    lo, hi = (lo, mid) if c < goal else (mid, hi)
                tg.append({"proposer": n, "target_vol": 0.5 * (lo + hi), "governed_dev_cash": goal})
                print(f"  vol target {n}: {0.5 * (lo + hi):.4f} (dev governed cash {goal:.3f})")
            pd.DataFrame(tg).to_csv(d / "vol_targets.csv", index=False)
            targets = pd.DataFrame(tg).set_index("proposer")["target_vol"]
        else:
            if not tgt_file.exists():
                raise SystemExit("run the dev diagnostic first: it calibrates the volatility targets on development data")
            targets = pd.read_csv(tgt_file).set_index("proposer")["target_vol"]
        vt_rows = []
        for n in names:
            v = vt_run(n, float(targets[n]))
            gv, un = gov[n], ung[n]
            dcv, lo_, hi_ = PM.paired_bootstrap(gv["net"].to_numpy(), v["net"].to_numpy(), PM.cvar, n_boot=1000)
            sg, sv, su = PM.summary(gv), PM.summary(v), PM.summary(un)
            vt_rows.append({"proposer": n, "target_vol": float(targets[n]), "cash_gov": sg["cash_share"],
                            "cash_vt": sv["cash_share"], "cvar_gov": sg["cvar95"], "cvar_vt": sv["cvar95"],
                            "cvar_ungov": su["cvar95"], "d_cvar_gov_minus_vt": dcv, "ci_lo": lo_, "ci_hi": hi_,
                            "sharpe_gov": sg["sharpe"], "sharpe_vt": sv["sharpe"], "mdd_gov": sg["max_dd"],
                            "mdd_vt": sv["max_dd"]})
        VT = pd.DataFrame(vt_rows)
        VT.to_csv(d / "voltarget.csv", index=False)
        L += ["", "## EXPLORATORY volatility-targeting baseline (target calibrated on development data)", "",
              "| proposer | target vol | cash gov / VT | CVaR95 gov / VT / ungov | dCVaR (gov - VT) [95% CI] | Sharpe gov / VT | MDD gov / VT |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r.proposer} | {r.target_vol:.3f} | {r.cash_gov:.3f} / {r.cash_vt:.3f} | {100*r.cvar_gov:.2f} / {100*r.cvar_vt:.2f} / "
              f"{100*r.cvar_ungov:.2f} | {100*r.d_cvar_gov_minus_vt:.2f} [{100*r.ci_lo:.2f}, {100*r.ci_hi:.2f}] | "
              f"{r.sharpe_gov:.2f} / {r.sharpe_vt:.2f} | {100*r.mdd_gov:.1f} / {100*r.mdd_vt:.1f} |" for r in VT.itertuples()]
    (d / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"done in {time.time() - T0:.0f}s\nHandoff: {make_zip(d, d.name)}")


if __name__ == "__main__":
    main()
