"""EXPLORATORY (post-test; no new hypothesis): entry-level distribution and uncertainty of the E3 test calibration.

Reads only results/test_e3_stage/entries.csv written by the confirmatory run (no panel, no test-data access).
Every test entry has a 230-day stream (no censoring), so the pooled exceedance frequency equals the mean of the
entry-level frequencies. Reports, per method and nominal level: pooled frequency and gap, the 10/50/90% quantiles and
range of entry-level frequencies, and 95% bootstrap intervals of the pooled frequency resampling (i) entry years,
(ii) ETFs and (iii) quarter-start cohorts; plus the pooled frequency by entry year and by market.
Output: results/test_e3_entry_distribution/{entry_distribution.csv, by_year.csv, by_market.csv, report.md, zip}
Usage (from code/):  python scripts/run_e3_entry_distribution.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reguard.utils.handoff import RESULTS_ROOT, Tee, make_zip, step_dir, write_env_info  # noqa: E402

STEP = "test_e3_entry_distribution"
METHODS = ["pool_aci", "cscrb", "aci_target", "fixed"]


def boot(e: pd.DataFrame, col: str, n=2000, seed=0):
    g = {k: v["bef_full"].to_numpy() for k, v in e.groupby(col)}
    keys = list(g)
    rng = np.random.default_rng(seed)
    b = [np.concatenate([g[k] for k in rng.choice(keys, len(keys))]).mean() for _ in range(n)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def main() -> None:
    d = step_dir(STEP)
    sys.stdout = Tee(d / "log.txt")
    write_env_info(d, seed=0)
    E = pd.read_csv(RESULTS_ROOT / "test_e3_stage" / "entries.csv")
    rows, by_year, by_mkt = [], [], []
    for var, a in (("primary", 0.05), ("alpha_0.01", 0.01)):
        for m in METHODS:
            e = E[(E["variant"] == var) & (E["method"] == m)]
            assert (e["n"] == e["n"].iloc[0]).all(), "unequal stream lengths: pooled != entry mean"
            b = e["bef_full"]
            r = {"alpha": a, "method": m, "entries": len(e), "etfs": e["asset"].nunique(), "markets": e["market"].nunique(),
                 "years": e["year"].nunique(), "stream_days": int(e["n"].iloc[0]), "pooled_bef": b.mean(),
                 "gap": abs(b.mean() - a), "q10": b.quantile(0.1), "median": b.median(), "q90": b.quantile(0.9),
                 "min": b.min(), "max": b.max(), "share_above_2alpha": float((b > 2 * a).mean())}
            for unit, col in (("year", "year"), ("etf", "asset"), ("cohort", "tau")):
                r[f"ci_{unit}_lo"], r[f"ci_{unit}_hi"] = boot(e, col)
            rows.append(r)
            by_year += [{"alpha": a, "method": m, "year": y, "pooled_bef": v} for y, v in e.groupby("year")["bef_full"].mean().items()]
            by_mkt += [{"alpha": a, "method": m, "market": k, "pooled_bef": v} for k, v in e.groupby("market")["bef_full"].mean().items()]
    R = pd.DataFrame(rows)
    R.to_csv(d / "entry_distribution.csv", index=False)
    pd.DataFrame(by_year).to_csv(d / "by_year.csv", index=False)
    pd.DataFrame(by_mkt).to_csv(d / "by_market.csv", index=False)
    L = ["# E3 test: entry-level calibration (EXPLORATORY, from saved entries)", "",
         "| alpha | method | pooled BEF | gap | entry 10% / 50% / 90% | range | CI years | CI ETFs | CI cohorts |",
         "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.alpha} | {r.method} | {r.pooled_bef:.4f} | {r.gap:.4f} | {r.q10:.4f} / {r.median:.4f} / {r.q90:.4f} | "
          f"{r.min:.4f}-{r.max:.4f} | [{r.ci_year_lo:.4f}, {r.ci_year_hi:.4f}] | [{r.ci_etf_lo:.4f}, {r.ci_etf_hi:.4f}] | "
          f"[{r.ci_cohort_lo:.4f}, {r.ci_cohort_hi:.4f}] |" for r in R.itertuples()]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"Handoff: {make_zip(d, STEP)}")


if __name__ == "__main__":
    main()
