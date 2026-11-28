"""EXPLORATORY (post-test; no new hypothesis): uncertainty of the E2 test AUROCs.

Reads only the E2 episodes already saved by the confirmatory run (data/interim/test_e2/episodes and the development
episodes in data/interim/e2/episodes_raw). It loads NO panel, so no new test-data access occurs and nothing is refitted.

Reports, for every single signal and both TRE versions, on the 817 test episodes (label g_cal, failure threshold =
upper tercile of development g_cal, exactly as in the confirmatory stage):
  * AUROC with a quarter-block bootstrap 95% CI (all markets' episodes of a quarter are resampled together);
  * AUROC by test year and by emerging/developed status;
  * the selection effect of choosing the "best single signal" on the test episodes themselves: the bootstrap
    distribution of the maximum AUROC over all single signals;
  * a reproduction check against results/test_e2_stage/scores.csv.
Output: results/test_e2_signal_ci/{signal_ci.csv, by_year.csv, by_group.csv, report.md, handoff zip}

Usage (from code/):  python scripts/run_e2_signal_ci.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from reguard.data.store import read_table  # noqa: E402
from reguard.tre import estimator as T  # noqa: E402
from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT, RESULTS_ROOT, Tee, make_zip, step_dir, write_env_info  # noqa: E402

STEP = "test_e2_signal_ci"
INTERIM = PROJECT_ROOT / "data" / "interim"
TEST_START = "2022-01-01"
N_BOOT = 2000


def block_boot(y, s_by_col: dict, tau, n_boot, seed=0):
    """Quarter-block bootstrap: returns {col: array of AUROCs} using the same resamples for every column."""
    uq = np.unique(tau)
    ix = {u: np.flatnonzero(tau == u) for u in uq}
    rng = np.random.default_rng(seed)
    out = {c: [] for c in s_by_col}
    for _ in range(n_boot):
        i = np.concatenate([ix[u] for u in rng.choice(uq, len(uq), replace=True)])
        for c, s in s_by_col.items():
            out[c].append(T._auc(y[i], s[i]))
    return {c: np.array(v, float) for c, v in out.items()}


def main() -> None:
    d = step_dir(STEP)
    sys.stdout = Tee(d / "log.txt")
    write_env_info(d, seed=0)
    t0 = time.time()
    print("EXPLORATORY: E2 test AUROC uncertainty from saved episodes (no panel loaded)")
    with open(CODE_ROOT / "configs" / "experiment" / "e2.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    orient = cfg["tre"]["signals"]
    lab = cfg["labels"]["primary"]
    dev = read_table(INTERIM / "e2", "episodes_raw")
    dev = dev[pd.to_datetime(dev["window_end"]) < pd.Timestamp(TEST_START)]
    g_star = float(np.quantile(dev[lab].dropna(), cfg["labels"]["failure_quantile"]))
    te = read_table(INTERIM / "test_e2", "episodes")
    te = te[te[lab].notna()].reset_index(drop=True)
    y = (te[lab] > g_star).to_numpy(int)
    tau = pd.to_datetime(te["tau"]).to_numpy()
    sig = T.oriented(te, orient)
    cols = {c: sig[c].to_numpy(float) for c in orient}
    cols.update({"TRE-LR": te["rho_lr"].to_numpy(float), "TRE-GBM": te["rho_gbm"].to_numpy(float)})
    print(f"  {len(te)} test episodes, failure threshold g* = {g_star:.4f} (dev upper tercile), fail rate {y.mean():.3f}")

    B = block_boot(y, cols, tau, N_BOOT)
    rows = []
    for c, s in cols.items():
        b = B[c][np.isfinite(B[c])]
        rows.append({"scorer": c, "auroc": T._auc(y, s), "ci_lo": float(np.quantile(b, 0.025)),
                     "ci_hi": float(np.quantile(b, 0.975)), "p_le_half": float(np.mean(b <= 0.5)), "n": int(np.isfinite(s).sum())})
    S = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    singles = [c for c in orient]
    mx = np.nanmax(np.vstack([B[c] for c in singles]), axis=0)
    best = S[S["scorer"].isin(singles)].iloc[0]
    sel = {"best_single": best["scorer"], "best_auroc": best["auroc"], "max_over_signals_ci_lo": float(np.quantile(mx, 0.025)),
           "max_over_signals_ci_hi": float(np.quantile(mx, 0.975))}
    S.to_csv(d / "signal_ci.csv", index=False)

    yr = pd.to_datetime(te["tau"]).dt.year.to_numpy()
    by_year = pd.DataFrame([{"scorer": c, **{str(Y): T._auc(y[yr == Y], s[yr == Y]) for Y in np.unique(yr)}} for c, s in cols.items()])
    by_year.to_csv(d / "by_year.csv", index=False)
    em = te["em_flag"].to_numpy(float) > 0.5
    by_group = pd.DataFrame([{"scorer": c, "emerging": T._auc(y[em], s[em]), "developed": T._auc(y[~em], s[~em]),
                              "n_emerging": int(em.sum()), "n_developed": int((~em).sum())} for c, s in cols.items()])
    by_group.to_csv(d / "by_group.csv", index=False)

    rep = RESULTS_ROOT / "test_e2_stage" / "scores.csv"
    check = "reported scores.csv not found"
    if rep.exists():
        r = pd.read_csv(rep)
        r = r[r["label"] == lab].set_index("scorer")["auroc"]
        diff = (S.set_index("scorer")["auroc"] - r).abs().dropna()
        check = f"max |AUROC - reported| over {len(diff)} scorers = {diff.max():.2e}"
    print("  reproduction check:", check)

    L = ["# E2 test AUROC uncertainty (EXPLORATORY, post-test, from saved episodes)", "",
         f"{len(te)} test episodes; failure = g_cal > {g_star:.4f} (development upper tercile); fail rate {y.mean():.3f}.",
         f"Quarter-block bootstrap ({N_BOOT} resamples, {len(np.unique(tau))} quarters). Reproduction: {check}.", "",
         "| scorer | AUROC | 95% CI | P(AUROC <= 0.5) |", "|---|---|---|---|"]
    L += [f"| {r.scorer} | {r.auroc:.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.p_le_half:.3f} |" for r in S.itertuples()]
    L += ["", f"Best single signal chosen on the test episodes: {sel['best_single']} (AUROC {sel['best_auroc']:.3f}). "
          f"Bootstrap 95% range of the maximum AUROC over all {len(singles)} single signals: "
          f"[{sel['max_over_signals_ci_lo']:.3f}, {sel['max_over_signals_ci_hi']:.3f}] (selection effect).", ""]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s\nHandoff: {make_zip(d, STEP)}")


if __name__ == "__main__":
    main()
