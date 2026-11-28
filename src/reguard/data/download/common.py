"""Shared helpers for all downloaders: paths, hashing, logging, retries."""

from __future__ import annotations

import csv
import hashlib
import time
from datetime import date, datetime
from pathlib import Path

import yaml

from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT

RAW_ROOT = PROJECT_ROOT / "data" / "raw"
DOCS_ROOT = PROJECT_ROOT / "docs"
LOG_PATH = DOCS_ROOT / "data_download_log.csv"
LOG_FIELDS = ["timestamp", "source", "item", "file", "bytes", "sha256", "status", "note"]


def load_config(name: str) -> dict:
    with open(CODE_ROOT / "configs" / "data" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def raw_dir(source: str, day: str | None = None) -> Path:
    d = RAW_ROOT / source / (day or date.today().isoformat())
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_download(source: str, item: str, path: Path | None, status: str, note: str = "") -> None:
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "item": item,
        "file": str(path.relative_to(PROJECT_ROOT)) if path and path.exists() else "",
        "bytes": path.stat().st_size if path and path.exists() else 0,
        "sha256": sha256(path) if path and path.exists() else "",
        "status": status,
        "note": note[:300],
    }
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def retry(fn, tries: int = 3, wait: float = 5.0, what: str = ""):
    """Call fn(); on exception wait and retry. Re-raises the last error."""
    last = None
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"    attempt {k}/{tries} failed for {what}: {type(exc).__name__}: {exc}")
            if k < tries:
                time.sleep(wait * k)
    raise last


def safe_name(ticker: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in ticker)
