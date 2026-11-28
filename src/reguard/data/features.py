"""Past-only features and forward targets for one asset's daily series.

Every function works on a single asset's series indexed by its own trading days (no
calendar filling, no invented prices). A feature at day t uses observations <= t only;
targets use observations t+1 ... t+h only. tests/test_no_lookahead.py checks both properties
by perturbing the future and the past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _minp(w: int, frac: float) -> int:
    return max(2, int(np.ceil(w * frac)))


def asset_features(df: pd.DataFrame, cfg: dict, bench_ret: pd.Series | None = None) -> pd.DataFrame:
    """df: index = trading dates (sorted), columns: ret (log), dollar_vol (optional), price (optional).

    bench_ret: benchmark log returns on the same dates (for beta/correlation); may be None.
    """
    f = cfg["features"]
    frac = f["min_obs_frac"]
    r = df["ret"]
    out = pd.DataFrame(index=df.index)
    for w in f["ret_windows"]:
        out[f"ret_{w}d"] = r if w == 1 else r.rolling(w, min_periods=_minp(w, frac)).sum()
    for w in f["vol_windows"]:
        out[f"vol_{w}d"] = r.rolling(w, min_periods=_minp(w, frac)).std() * np.sqrt(252)
    w = f["vol_windows"][-1]
    out[f"dvol_{w}d"] = np.sqrt((r.clip(upper=0) ** 2).rolling(w, min_periods=_minp(w, frac)).mean()) * np.sqrt(252)
    out[f"skew_{w}d"] = r.rolling(w, min_periods=_minp(w, frac)).skew()
    L, S = f["mom_long"], f["mom_skip"]
    out["mom_12_1"] = r.shift(S).rolling(L - S, min_periods=_minp(L - S, frac)).sum()
    out["rev_5d"] = -out["ret_5d"]
    # drawdown from the running max of the cumulative log-return index over the window
    cum = r.fillna(0).cumsum()
    dw = f["maxdd_window"]
    out[f"dd_{dw}d"] = cum - cum.rolling(dw, min_periods=_minp(dw, frac)).max()

    if "dollar_vol" in df and df["dollar_vol"].notna().any():
        lw = f["liq_window"]
        dv = df["dollar_vol"].where(df["dollar_vol"] > 0)
        out[f"logdv_{lw}d"] = np.log(dv.rolling(lw, min_periods=_minp(lw, frac)).mean())
        out["dv_trend"] = np.log(dv.rolling(5, min_periods=3).mean() / dv.rolling(60, min_periods=_minp(60, frac)).mean())
        illiq = (r.abs() / dv) * 1e6
        out[f"amihud_{lw}d"] = np.log1p(illiq.rolling(lw, min_periods=_minp(lw, frac)).mean())

    if bench_ret is not None:
        bw = f["beta_window"]
        b = bench_ret.reindex(df.index)
        cov = r.rolling(bw, min_periods=_minp(bw, frac)).cov(b)
        var = b.rolling(bw, min_periods=_minp(bw, frac)).var()
        out[f"beta_{bw}d"] = cov / var
        out[f"corr_{bw}d"] = r.rolling(bw, min_periods=_minp(bw, frac)).corr(b)
    return out


def forward_targets(ret: pd.Series, horizons: list[int], rf_daily: pd.Series | None = None,
                    bench_ret: pd.Series | None = None, end_value: float | None = None) -> pd.DataFrame:
    """Forward log-return targets over the next h trading days of this asset.

    y_ret_hd   = sum_{k=1..h} r_{t+k}
    y_xs_hd    = y_ret_hd - h * rf_t          (rf known at t; None -> column omitted)
    y_rel_hd   = y_ret_hd - sum bench_{t+k}   (market-relative; None -> omitted)
    y_dir_hd   = 1[y_xs_hd > 0] (or y_ret if no rf)
    tgt_end_hd = date of t+h (used for purging/embargo)

    end_value: if not None, the series is treated as ending with a terminal (delisting) simple
    return `end_value` applied once after the last observation; horizons that run past the end
    then compound the available returns plus log(1+end_value). If None, those targets are NaN.
    """
    if end_value is not None:
        end_value = max(end_value, -0.99)    # -100% is -inf in log space; floor at -99% (exact value kept elsewhere)
    idx = ret.index
    n = len(ret)
    r = ret.to_numpy(dtype=float)
    out = pd.DataFrame(index=idx)
    csum = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(r))])
    miss = np.concatenate([[0], np.cumsum(np.isnan(r))])
    dates = idx.to_numpy()
    b = None if bench_ret is None else bench_ret.reindex(idx).to_numpy(dtype=float)
    bsum = None if b is None else np.concatenate([[0.0], np.nancumsum(np.nan_to_num(b))])
    bmiss = None if b is None else np.concatenate([[0], np.cumsum(np.isnan(b))])
    for h in horizons:
        i = np.arange(n)
        j = i + h                       # last row inside the horizon
        full = j <= n - 1
        jj = np.minimum(j, n - 1)
        y = csum[jj + 1] - csum[i + 1]
        nmiss = miss[jj + 1] - miss[i + 1]
        y = np.where(nmiss > 0, np.nan, y)          # never fill a missing return inside a horizon
        if end_value is None:
            y = np.where(full, y, np.nan)
        else:
            y = np.where(full, y, y + np.log1p(end_value))
            y[i == n - 1] = np.log1p(end_value)       # last observed day: only the terminal return
        end = np.where(full, dates[jj], dates[-1]) if len(dates) else dates
        out[f"y_ret_{h}d"] = y
        if rf_daily is not None:
            rf = rf_daily.reindex(idx).to_numpy(dtype=float)
            out[f"y_xs_{h}d"] = y - h * rf
        if b is not None:
            yb = bsum[jj + 1] - bsum[i + 1]
            yb = np.where((bmiss[jj + 1] - bmiss[i + 1]) > 0, np.nan, yb)
            out[f"y_rel_{h}d"] = np.where(full, y - yb, np.nan)
        base = out[f"y_xs_{h}d"] if rf_daily is not None else out[f"y_ret_{h}d"]
        out[f"y_dir_{h}d"] = np.where(base.isna(), np.nan, (base > 0).astype(float))
        out[f"tgt_end_{h}d"] = pd.to_datetime(end)
        if end_value is None:
            out.loc[~full, f"tgt_end_{h}d"] = pd.NaT
    return out
