"""Download daily OHLCV, dividends and splits from Yahoo Finance via yfinance.

Each ticker is saved untouched (as returned) to data/raw/yahoo/<date>/<ticker>.csv.
Existing files from the same day are skipped, so an interrupted run can simply be re-run.
"""

from __future__ import annotations

import time

import pandas as pd

from .common import log_download, raw_dir, retry, safe_name

SOURCE = "yahoo"
MIN_ROWS = 250  # less than ~1 year of data means Yahoo has no real history for this ticker


def _fetch(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start, auto_adjust=False, actions=True, interval="1d")
    if df is None or df.empty:
        raise RuntimeError("empty result")
    if len(df) < MIN_ROWS:
        raise RuntimeError(f"only {len(df)} rows returned (no usable history)")
    df = df.copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df


def download(items: list[dict], start: str, group: str, day: str | None = None, pause: float = 1.0) -> dict:
    out_dir = raw_dir(SOURCE, day) / group
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, failed, skipped = [], [], []
    for i, it in enumerate(items, 1):
        t = it["ticker"]
        path = out_dir / f"{safe_name(t)}.csv"
        if path.exists() and path.stat().st_size > 0:
            with open(path, encoding="utf-8") as fh:
                n_lines = sum(1 for _ in fh)
            if n_lines > MIN_ROWS:
                skipped.append(t)
                continue
        print(f"  [{i}/{len(items)}] {group}: {t} ({it.get('country', '')})")
        try:
            df = retry(lambda: _fetch(t, start), tries=3, wait=5.0, what=t)
            df.to_csv(path)
            log_download(SOURCE, t, path, "ok", f"{len(df)} rows {df.index.min().date()}..{df.index.max().date()}")
            ok.append(t)
        except Exception as exc:  # noqa: BLE001
            log_download(SOURCE, t, None, "failed", f"{type(exc).__name__}: {exc}")
            failed.append(t)
        time.sleep(pause)  # be polite to Yahoo; avoids rate limiting
    return {"ok": ok, "failed": failed, "skipped": skipped, "dir": str(out_dir)}
