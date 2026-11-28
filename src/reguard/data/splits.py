"""Walk-forward evaluation windows with embargo and purging (development period only).

For window w with evaluation days [eval_start, eval_end]:
  * train rows: date <= train_end, where train_end is `embargo` market days before eval_start;
  * purge: a train row is also dropped if any of its target end dates >= eval_start
    (protects illiquid assets whose h-day horizon spans more calendar days);
  * eval_end < test_start always (the locked test is never part of a window).
"""

from __future__ import annotations

import pandas as pd


def make_windows(cal: pd.DatetimeIndex, first_window: str, test_start: str, embargo: int,
                 min_train_days: int, freq: str = "quarterly") -> pd.DataFrame:
    cal = pd.DatetimeIndex(sorted(cal))
    ts = pd.Timestamp(test_start)
    cal = cal[cal < ts]
    if freq != "quarterly":
        raise ValueError("only quarterly windows are implemented")
    periods = cal.to_period("Q")
    rows = []
    for q in pd.period_range(pd.Timestamp(first_window).to_period("Q"), periods.max(), freq="Q"):
        days = cal[periods == q]
        if len(days) == 0:
            continue
        p0 = cal.get_loc(days[0])
        tpos = p0 - embargo - 1
        if tpos < min_train_days - 1:
            continue
        rows.append({"window_id": f"W{q.year}Q{q.quarter}", "train_start": cal[0], "train_end": cal[tpos],
                     "embargo_start": cal[tpos + 1], "eval_start": days[0], "eval_end": days[-1],
                     "n_eval_days": len(days), "n_train_days": tpos + 1})
    w = pd.DataFrame(rows)
    assert (w["eval_end"] < ts).all()
    return w


def train_mask(df: pd.DataFrame, window: pd.Series, horizons: list[int], date_col: str = "date") -> pd.Series:
    m = df[date_col] <= window["train_end"]
    for h in horizons:
        c = f"tgt_end_{h}d"
        if c in df:
            m &= ~(df[c] >= window["eval_start"])        # NaT passes (target missing anyway)
    return m


def eval_mask(df: pd.DataFrame, window: pd.Series, date_col: str = "date") -> pd.Series:
    return (df[date_col] >= window["eval_start"]) & (df[date_col] <= window["eval_end"])


def annual_refit_plan(splits: pd.DataFrame, cal: pd.DatetimeIndex, cal_days: int, embargo: int,
                      first_year: int | None = None) -> list[dict]:
    """One model refit per calendar year at the year's first walk-forward window.

    fit block  : dates <= fit_end (embargo of `embargo` market days before the calibration block)
    calib block: the last `cal_days` market days of the training set (split-conformal residuals)
    The model is used for every window of that year (its training data are then even older).
    """
    splits = splits.copy()
    splits["year"] = splits["eval_start"].dt.year
    plan = []
    for y, g in splits.groupby("year"):
        if first_year and y < first_year:
            continue
        w0 = g.iloc[0]
        te = cal.get_loc(w0["train_end"])
        cs = te - cal_days + 1
        fit_end = cs - embargo - 1
        if fit_end < 250:
            continue
        plan.append({"year": int(y), "w0": w0, "windows": g.reset_index(drop=True),
                     "fit_window": pd.Series({"train_end": cal[fit_end], "eval_start": cal[cs]}),
                     "cal_start": cal[cs], "train_end": w0["train_end"],
                     "eval_start": g["eval_start"].min(), "eval_end": g["eval_end"].max()})
    return plan


def test_windows(cal: pd.DatetimeIndex, start: str, end: str, embargo: int, min_train_days: int) -> pd.DataFrame:
    """Quarterly windows whose evaluation starts on/after `start` and ends on/before `end` (Phase 9 / pseudo-test)."""
    w = make_windows(cal, start, (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), embargo, min_train_days)
    w = w[w["eval_start"] >= pd.Timestamp(start)]
    # keep only complete quarters (a window must end on the quarter's last available day <= end)
    q_end = w["eval_start"].dt.to_period("Q").dt.end_time.dt.normalize()
    return w[q_end <= pd.Timestamp(end)].reset_index(drop=True)
