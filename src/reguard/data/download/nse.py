"""Download NSE (India) daily equity bhavcopy zip files, untouched.

Files go to data/raw/nse/bhavcopy/<YYYY>/<original file name>.
HTTP 404 on a weekday means an exchange holiday (no file) and is not an error.
A manifest (data/raw/nse/manifest.csv) records the outcome for every date, so runs resume.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from .common import RAW_ROOT, log_download

SOURCE = "nse"
BASE_DIR = RAW_ROOT / "nse"
MANIFEST = BASE_DIR / "manifest.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Referer": "https://www.nseindia.com/all-reports",
}
METHOD_USED: dict[str, int] = {"requests": 0, "requests_after_cookies": 0, "curl": 0}


def _prime(session: requests.Session) -> None:
    """Visit the NSE home and reports pages so the session gets the cookies NSE expects."""
    for u in ("https://www.nseindia.com", "https://www.nseindia.com/all-reports"):
        try:
            session.get(u, headers=HEADERS, timeout=30)
        except requests.RequestException:
            pass


def _curl(url: str) -> tuple[int, bytes]:
    curl = shutil.which("curl")
    if not curl:
        return 0, b""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "f.bin"
        cmd = [curl, "-sS", "-L", "--compressed", "-o", str(out), "-w", "%{http_code}",
               "-A", HEADERS["User-Agent"], "-H", "Referer: https://www.nseindia.com/", url]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            code = int(res.stdout.strip() or 0)
        except Exception:  # noqa: BLE001
            return 0, b""
        return code, out.read_bytes() if out.exists() else b""


def url_for(d: date, cfg: dict) -> str:
    if d >= date.fromisoformat(cfg["format_switch_date"]):
        return cfg["url_new"].format(yyyymmdd=d.strftime("%Y%m%d"))
    mon = d.strftime("%b").upper()
    return cfg["url_old"].format(yyyy=d.year, MON=mon, dd=d.strftime("%d"))


def _read_manifest() -> dict[str, dict]:
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return {r["date"]: r for r in csv.DictReader(f)}


def _append_manifest(row: dict) -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "status", "http", "file", "bytes", "checked_at"])
        if new:
            w.writeheader()
        w.writerow(row)


def _fetch(session: requests.Session, url: str) -> tuple[int, bytes]:
    """Try requests; on 403 refresh cookies and retry; if still blocked, fall back to curl."""
    r = session.get(url, headers=HEADERS, timeout=40)
    if r.status_code == 200 and r.content[:2] == b"PK":
        METHOD_USED["requests"] += 1
        return r.status_code, r.content
    if r.status_code in (401, 403):
        _prime(session)
        r = session.get(url, headers=HEADERS, timeout=40)
        if r.status_code == 200 and r.content[:2] == b"PK":
            METHOD_USED["requests_after_cookies"] += 1
            return r.status_code, r.content
        code, content = _curl(url)
        if code == 200 and content[:2] == b"PK":
            METHOD_USED["curl"] += 1
            return code, content
        if code == 404:
            return 404, b""
    return r.status_code, r.content


def download(cfg: dict, dates: list[date], pause: float = 0.35) -> dict:
    session = requests.Session()
    _prime(session)
    done = _read_manifest()
    counts = {"ok": 0, "holiday": 0, "failed": 0, "skipped": 0}
    failed_dates = []
    t0 = time.time()
    for i, d in enumerate(dates, 1):
        key = d.isoformat()
        prev = done.get(key)
        if prev and prev["status"] in ("ok", "holiday"):
            counts["skipped"] += 1
            continue
        url = url_for(d, cfg)
        fname = url.rsplit("/", 1)[-1]
        out = BASE_DIR / "bhavcopy" / str(d.year) / fname
        status, http, nbytes = "failed", "", 0
        for attempt in range(3):
            try:
                code, content = _fetch(session, url)
                http = str(code)
                if code == 200 and content[:2] == b"PK":
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(content)
                    status, nbytes = "ok", len(content)
                    break
                if code == 404:
                    status = "holiday"
                    break
                time.sleep(3 * (attempt + 1))  # 403/429/5xx or HTML page: back off and retry
            except requests.RequestException as exc:
                http = type(exc).__name__
                time.sleep(3 * (attempt + 1))
        _append_manifest({"date": key, "status": status, "http": http,
                          "file": str(out.relative_to(RAW_ROOT.parent.parent)) if status == "ok" else "",
                          "bytes": nbytes, "checked_at": datetime.now().isoformat(timespec="seconds")})
        counts[status] += 1
        if status == "failed":
            failed_dates.append(key)
        if i % 100 == 0 or i == len(dates):
            el = time.time() - t0
            print(f"  {i}/{len(dates)} dates  ok={counts['ok']} holiday={counts['holiday']} "
                  f"failed={counts['failed']} skipped={counts['skipped']}  ({el / 60:.1f} min)")
        time.sleep(pause)
    log_download(SOURCE, f"bhavcopy {dates[0]}..{dates[-1]}", None, "summary",
                 f"ok={counts['ok']} holiday={counts['holiday']} failed={counts['failed']} skipped={counts['skipped']} methods={METHOD_USED}")
    print(f"  download methods that worked: {METHOD_USED}")
    return {"counts": counts, "failed_dates": failed_dates}


def weekdays(start: str, end: str | None) -> list[date]:
    last = date.fromisoformat(end) if end else date.today() - timedelta(days=1)
    return [ts.date() for ts in pd.bdate_range(start, last)]
