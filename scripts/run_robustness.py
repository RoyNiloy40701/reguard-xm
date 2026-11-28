"""EXPLORATORY robustness checks after the confirmatory test (no new hypothesis; no panel loaded; no test-data access).

Reads only saved outputs:
  data/interim/e2/episodes_raw, data/interim/test_e2/episodes   (E2 episodes with signals, labels and TRE scores)
  results/e2/scores.csv                                          (development AUROCs: selects the signal in advance)
  results/test_e3_stage/entries.csv                              (E3 entries)

E2
  (a) TRE versus the single signal with the highest DEVELOPMENT AUROC (selected before the test), with three
      resampling schemes: quarter blocks (as in H1), market clusters, and a two-way market x quarter bootstrap.
  (b) Probability quality of the TRE scores (isotonic-calibrated probabilities): Brier score, log loss and AUPRC on
      the test, against two constant forecasts (development failure rate; test failure rate, an oracle), plus a
      10-bin reliability table.
  (c) The main single-signal AUROC intervals under market-cluster and two-way resampling.
E3
  (d) 95% intervals of the pooled test exceedance frequency resampling markets (42 clusters) and two-way
      market x entry-year.
Output: results/test_robustness/{e2_dev_selected.csv, e2_probability.csv, e2_reliability.csv, e2_auc_resampling.csv,
        e3_resampling.csv, report.md, handoff zip}
Usage (from code/):  python scripts/run_robustness.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from reguard.data.store import read_table  # noqa: E402
from reguard.tre import estimator as T  # noqa: E402
from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT, RESULTS_ROOT, Tee, make_zip, step_dir, write_env_info  # noqa: E402

STEP = "test_robustness"
INTERIM = PROJECT_ROOT / "data" / "interim"
TEST_START = "2022-01-01"
B = 2000


def resample_idx(kind, market, period, rng):
    """Row indices of one bootstrap sample. kind: 'quarter', 'market' or 'twoway' (pigeonhole: markets x periods)."""
    if kind in ("quarter", "market"):
        g = period if kind == "quarter" else market
        u = np.unique(g)
        ix = {k: np.flatnonzero(g == k) for k in u}
        return np.concatenate([ix[k] for k in rng.choice(u, len(u))])
    um, up = np.unique(market), np.unique(period)
    cm = pd.Series(rng.choice(um, len(um))).value_counts()
    cp_ = pd.Series(rng.choice(up, len(up))).value_counts()
    wm = pd.Series(market).map(cm).fillna(0).to_numpy(int)
    wp = pd.Series(period).map(cp_).fillna(0).to_numpy(int)
    return np.repeat(np.arange(len(market)), wm * wp)


def boot(fn, market, period, kinds=("quarter", "market", "twoway"), seed=0):
    out = {}
    for k in kinds:
        rng = np.random.default_rng(seed)
        v = np.array([fn(resample_idx(k, market, period, rng)) for _ in range(B)], float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), float(np.mean(v <= 0)))
    return out


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main() -> None:
    d = step_dir(STEP)
    sys.stdout = Tee(d / "log.txt")
    write_env_info(d, seed=0)
    t0 = time.time()
    print("EXPLORATORY robustness checks from saved outputs (no panel loaded)")
    with open(CODE_ROOT / "configs" / "experiment" / "e2.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    orient, lab = cfg["tre"]["signals"], cfg["labels"]["primary"]
    dev = read_table(INTERIM / "e2", "episodes_raw")
    dev = dev[pd.to_datetime(dev["window_end"]) < pd.Timestamp(TEST_START)]
    g_star = float(np.quantile(dev[lab].dropna(), cfg["labels"]["failure_quantile"]))
    te = read_table(INTERIM / "test_e2", "episodes")
    te = te[te[lab].notna()].reset_index(drop=True)
    y = (te[lab] > g_star).to_numpy(int)
    mk, q = te["market"].astype(str).to_numpy(), pd.to_datetime(te["tau"]).astype(str).to_numpy()
    sig = T.oriented(te, orient)
    tre = {"TRE-LR": te["rho_lr"].to_numpy(float), "TRE-GBM": te["rho_gbm"].to_numpy(float)}

    # (a) development-selected comparator
    ds = pd.read_csv(RESULTS_ROOT / "e2" / "scores.csv")
    ds = ds[(ds["label"] == lab) & ds["scorer"].isin(list(orient))].sort_values("auroc", ascending=False)
    best_dev, dev_rate = ds["scorer"].iloc[0], float(ds["fail_rate"].iloc[0])
    b = sig[best_dev].to_numpy(float)
    rows = []
    for name, t in tre.items():
        est = T._auc(y, t) - T._auc(y, b)
        ci = boot(lambda i: T._auc(y[i], t[i]) - T._auc(y[i], b[i]), mk, q)
        rows.append({"tre": name, "comparator": best_dev, "auroc_tre": T._auc(y, t), "auroc_comp": T._auc(y, b), "diff": est,
                     **{f"{k}_{s}": v[j] for k, v in ci.items() for j, s in enumerate(("lo", "hi", "p_le0"))}})
    A = pd.DataFrame(rows)
    A.to_csv(d / "e2_dev_selected.csv", index=False)

    # (b) probability quality
    prob = []
    for name, p in tre.items():
        prob.append({"forecast": name, "brier": float(np.mean((p - y) ** 2)), "log_loss": logloss(y, p),
                     "auprc": float(average_precision_score(y, p)), "mean_p": float(p.mean())})
    for name, c in (("constant: development rate", dev_rate), ("constant: test rate (oracle)", float(y.mean()))):
        p = np.full(len(y), c)
        prob.append({"forecast": name, "brier": float(np.mean((p - y) ** 2)), "log_loss": logloss(y, p),
                     "auprc": float(y.mean()), "mean_p": c})
    Pq = pd.DataFrame(prob)
    Pq.to_csv(d / "e2_probability.csv", index=False)
    rel = []
    for name, p in tre.items():
        bins = np.clip((p * 10).astype(int), 0, 9)
        for k in range(10):
            m = bins == k
            if m.any():
                rel.append({"tre": name, "bin": f"{k / 10:.1f}-{(k + 1) / 10:.1f}", "n": int(m.sum()),
                            "mean_p": float(p[m].mean()), "fail_rate": float(y[m].mean())})
    pd.DataFrame(rel).to_csv(d / "e2_reliability.csv", index=False)

    # (c) single-signal AUROC intervals under alternative resampling
    rs = []
    for c in ["ks_mean", "abs_log_vol_ratio", "mmd", "xs_atypicality", "em_flag", "ks_max"] + list(tre):
        s = tre[c] if c in tre else sig[c].to_numpy(float)
        ci = boot(lambda i: T._auc(y[i], s[i]), mk, q, kinds=("market", "twoway"))
        rs.append({"scorer": c, "auroc": T._auc(y, s), **{f"{k}_{n}": v[j] for k, v in ci.items() for j, n in enumerate(("lo", "hi"))}})
    R = pd.DataFrame(rs)
    R.to_csv(d / "e2_auc_resampling.csv", index=False)

    # (d) E3 pooled frequency under market and two-way resampling
    E = pd.read_csv(RESULTS_ROOT / "test_e3_stage" / "entries.csv")
    e3 = []
    for var, a in (("primary", 0.05), ("alpha_0.01", 0.01)):
        for m in ("pool_aci", "aci_target", "fixed"):
            e = E[(E["variant"] == var) & (E["method"] == m)].reset_index(drop=True)
            v = e["bef_full"].to_numpy()
            ci = boot(lambda i: v[i].mean() - a, e["market"].astype(str).to_numpy(), e["year"].astype(str).to_numpy(),
                      kinds=("market", "twoway"))
            e3.append({"alpha": a, "method": m, "pooled_bef": v.mean(),
                       **{f"{k}_{n}": v_[j] + a for k, v_ in ci.items() for j, n in enumerate(("lo", "hi"))}})
    E3 = pd.DataFrame(e3)
    E3.to_csv(d / "e3_resampling.csv", index=False)

    L = ["# Robustness checks (EXPLORATORY, from saved outputs)", "",
         f"E2: {len(te)} test episodes, {len(np.unique(mk))} markets, {len(np.unique(q))} quarters; failure threshold "
         f"{g_star:.4f}; failure rate development {dev_rate:.3f}, test {y.mean():.3f}.", "",
         f"## (a) TRE vs the development-selected signal ({best_dev})", "",
         "| TRE | AUROC TRE | AUROC comparator | diff | CI quarter blocks | CI markets | CI two-way |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.tre} | {r.auroc_tre:.3f} | {r.auroc_comp:.3f} | {r.diff:+.3f} | [{r.quarter_lo:+.3f}, {r.quarter_hi:+.3f}] | "
          f"[{r.market_lo:+.3f}, {r.market_hi:+.3f}] | [{r.twoway_lo:+.3f}, {r.twoway_hi:+.3f}] |" for r in A.itertuples()]
    L += ["", "## (b) Probability quality of TRE scores (test)", "", "| forecast | Brier | log loss | AUPRC | mean p |", "|---|---|---|---|---|"]
    L += [f"| {r.forecast} | {r.brier:.4f} | {r.log_loss:.4f} | {r.auprc:.3f} | {r.mean_p:.3f} |" for r in Pq.itertuples()]
    L += ["", "## (c) AUROC intervals with market-cluster and two-way resampling", "", "| scorer | AUROC | CI markets | CI two-way |", "|---|---|---|---|"]
    L += [f"| {r.scorer} | {r.auroc:.3f} | [{r.market_lo:.3f}, {r.market_hi:.3f}] | [{r.twoway_lo:.3f}, {r.twoway_hi:.3f}] |" for r in R.itertuples()]
    L += ["", "## (d) E3 pooled exceedance frequency, alternative resampling", "", "| alpha | method | pooled | CI markets | CI two-way (market x year) |", "|---|---|---|---|---|"]
    L += [f"| {r.alpha} | {r.method} | {r.pooled_bef:.4f} | [{r.market_lo:.4f}, {r.market_hi:.4f}] | [{r.twoway_lo:.4f}, {r.twoway_hi:.4f}] |" for r in E3.itertuples()]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s\nHandoff: {make_zip(d, STEP)}")


if __name__ == "__main__":
    main()
