"""EXPLORATORY (development data only; no test access): China exposure of the E4 portfolios.

China is represented by two ETFs (FXI, MCHI); the 0.15 position cap applies per ETF, so a portfolio can hold up to
0.30 in China. This script re-runs the development E4 backtests (2018-2021, same code and settings) and records, at
every rebalance, the combined weight in the two Chinese ETFs for each proposer, ungoverned and governed.
Output: results/e4_china_exposure/{china_weights.csv, summary.csv, report.md, handoff zip}
Usage (from code/):  python scripts/run_e4_china_exposure.py [--no-ppo]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import run_e4  # noqa: E402
from reguard.data import store  # noqa: E402
from reguard.portfolio import backtest as BT  # noqa: E402
from reguard.portfolio.data import Market  # noqa: E402
from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT, Tee, make_zip, step_dir, write_env_info  # noqa: E402

CN = ["FXI", "MCHI"]
REC: dict = {"rows": [], "ci": []}
_orig_project = BT.project


def logged_project(*a, **k):
    w, info = _orig_project(*a, **k)
    if REC["rows"]:
        REC["rows"][-1]["china_weight_final"] = float(w[REC["ci"]].sum())
    return w, info


BT.project = logged_project


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ppo", action="store_true")
    a = ap.parse_args()
    d = step_dir("e4_china_exposure")
    sys.stdout = Tee(d / "log.txt")
    write_env_info(d, seed=0)
    with open(CODE_ROOT / "configs" / "experiment" / "e4.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    panel = store.load_panel(cfg["panel"])
    mkt = Market(panel, cfg["min_history"])
    ci = [mkt.assets.index(c) for c in CN if c in mkt.assets]
    REC["ci"] = ci
    fc = store.read_table(PROJECT_ROOT / "data" / "interim" / "e4", "forecasts")
    mu20 = fc.pivot(index="date", columns="asset", values="mu20")
    props = run_e4.classical(mkt, cfg)
    pool = BT.reference_pool(mkt, mu20, cfg, props["equal_weight"])
    run_e4.CACHE = PROJECT_ROOT / "data" / "interim" / "e4"
    ppo = {} if a.no_ppo else run_e4.ppo_models(mkt, cfg, print)
    ea, eb = cfg["periods"]["eval"]

    def wrap(name, gov, fn):
        def f(t, w, mu, S, av):
            x = fn(t, w, mu, S, av)
            REC["rows"].append({"proposer": name, "governed": gov, "date": mkt.dates[t], "n_available": int(av.sum()),
                                "china_avail": int(av[ci].sum()), "china_weight_proposed": float(x[ci].sum()),
                                "china_weight_final": float(x[ci].sum())})   # overwritten by the projection if governed
            return x
        return f

    for name, fn in {**props, **ppo}.items():
        for gov in (False, True):
            BT.run_backtest(mkt, ea, eb, wrap(name, gov, fn), mu20, cfg, governed=gov, pool=pool)
        print(f"  {name} done")
    W = pd.DataFrame(REC["rows"])
    W.to_csv(d / "china_weights.csv", index=False)
    seeds = [k for k in ppo]
    if seeds:
        ens = W[W["proposer"].isin(seeds)].groupby(["governed", "date"], as_index=False)[["china_weight_final", "n_available"]].mean()
        W = pd.concat([W[~W["proposer"].isin(seeds)], ens.assign(proposer="ppo_ensemble")], ignore_index=True)
    S = (W.groupby(["proposer", "governed"])
          .agg(mean_china=("china_weight_final", "mean"), max_china=("china_weight_final", "max"),
               equal_share=("n_available", lambda n: float(np.mean(2 / n))))
          .reset_index())
    S.to_csv(d / "summary.csv", index=False)
    L = ["# E4 China exposure (development 2018-2021; EXPLORATORY)", "",
         "Combined weight of FXI and MCHI in the held portfolio after each rebalance (after the projection for governed "
         "runs). 'equal_share' = 2 / number of available ETFs, China's share in an equal-weight portfolio.", "",
         "| proposer | governed | mean China weight | max China weight | 2/N |", "|---|---|---|---|---|"]
    L += [f"| {r.proposer} | {r.governed} | {r.mean_china:.3f} | {r.max_china:.3f} | {r.equal_share:.3f} |" for r in S.itertuples()]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"Handoff: {make_zip(d, d.name)}")


if __name__ == "__main__":
    main()
