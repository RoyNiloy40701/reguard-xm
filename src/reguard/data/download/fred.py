"""Download FRED series (FX, rates, VIX) using the FRED API key stored in code/.env."""

from __future__ import annotations

import os
import time

import pandas as pd

from reguard.utils.handoff import CODE_ROOT

from .common import log_download, raw_dir, retry

SOURCE = "fred"


def _api():
    from dotenv import load_dotenv
    from fredapi import Fred

    load_dotenv(CODE_ROOT / ".env")
    key = os.getenv("FRED_API_KEY", "")
    if not key or "put_your" in key:
        raise RuntimeError(
            "FRED_API_KEY missing. Copy code/.env.example to code/.env and paste your key (see README)."
        )
    return Fred(api_key=key)


def download(cfg: dict, start: str, day: str | None = None) -> dict:
    fred = _api()
    out_dir = raw_dir(SOURCE, day)
    series = [dict(s, group="rates") for s in cfg["rates"]] + [dict(s, group="fx") for s in cfg["fx"]]
    ok, failed, skipped = [], [], []
    for i, s in enumerate(series, 1):
        sid = s["id"]
        path = out_dir / f"{sid}.csv"
        if path.exists() and path.stat().st_size > 0:
            skipped.append(sid)
            continue
        print(f"  [{i}/{len(series)}] FRED {sid}")
        try:
            ser = retry(lambda: fred.get_series(sid, observation_start=start), tries=3, wait=3.0, what=sid)
            df = pd.DataFrame({sid: ser})
            df.index.name = "Date"
            df.to_csv(path)
            log_download(SOURCE, sid, path, "ok", f"{ser.notna().sum()} non-missing values")
            ok.append(sid)
        except Exception as exc:  # noqa: BLE001
            log_download(SOURCE, sid, None, "failed", f"{type(exc).__name__}: {exc}")
            failed.append(sid)
        time.sleep(0.3)
    return {"ok": ok, "failed": failed, "skipped": skipped, "dir": str(out_dir)}
