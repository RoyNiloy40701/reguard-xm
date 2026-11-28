"""Processed-data storage, raw-snapshot discovery and the locked final test.

Development rows (date < test_start) go to data/processed/<panel>.parquet.
Test rows (date >= test_start) go to data/processed/locked/<panel>__TEST.parquet and can only be
read through `load_panel(..., part="test", unlock_reason=...)` with REGUARD_UNLOCK_TEST=1 set.
Every attempt (allowed or refused) is appended to docs/test_access_log.csv.
"""

from __future__ import annotations

import csv
import getpass
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from reguard.utils.handoff import CODE_ROOT, PROJECT_ROOT

RAW_ROOT = Path(os.environ.get("REGUARD_RAW_ROOT", PROJECT_ROOT / "data" / "raw"))
PROCESSED_ROOT = Path(os.environ.get("REGUARD_PROCESSED_ROOT", PROJECT_ROOT / "data" / "processed"))
LOCKED_ROOT = PROCESSED_ROOT / "locked"
DOCS_ROOT = PROJECT_ROOT / "docs"
ACCESS_LOG = DOCS_ROOT / "test_access_log.csv"


class TestLockedError(PermissionError):
    """Raised when code tries to read the locked final-test data without an explicit unlock."""


def load_yaml(name: str) -> dict:
    with open(CODE_ROOT / "configs" / "data" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def latest_snapshot(source: str) -> Path:
    """Newest dated folder data/raw/<source>/YYYY-MM-DD."""
    base = RAW_ROOT / source
    days = sorted(p for p in base.iterdir() if p.is_dir() and p.name[:4].isdigit())
    if not days:
        raise FileNotFoundError(f"No dated snapshot folder under {base}")
    return days[-1]


# ---------------------------------------------------------------------------
def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _path(folder: Path, name: str) -> Path:
    return folder / (f"{name}.parquet" if _has_parquet() else f"{name}.pkl")


def write_table(df: pd.DataFrame, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = _path(folder, name)
    if p.suffix == ".parquet":
        df.to_parquet(p, index=False)
    else:
        df.to_pickle(p)
    return p


def read_table(folder: Path, name: str) -> pd.DataFrame:
    for ext in (".parquet", ".pkl"):
        p = folder / f"{name}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_pickle(p)
    raise FileNotFoundError(f"{folder / name}.[parquet|pkl] not found — run scripts/build_dataset.py first")


# ---------------------------------------------------------------------------
def save_panel(df: pd.DataFrame, name: str, test_start: str, horizons: list[int],
               date_col: str = "date") -> dict:
    """Split at test_start and write dev and locked-test parts.

    Development targets whose horizon reaches into the test period are set to NaN (boundary purge),
    so no test-period return ever enters development training or validation.
    """
    ts = pd.Timestamp(test_start)
    dev = df[df[date_col] < ts].copy()
    test = df[df[date_col] >= ts].copy()
    n_purged = 0
    for h in horizons:
        end_col = f"tgt_end_{h}d"
        if end_col in dev.columns:
            bad = dev[end_col] >= ts
            n_purged += int(bad.sum())
            for c in [c for c in dev.columns if c.endswith(f"_{h}d") and c.startswith(("y_", "tgt_"))]:
                dev.loc[bad, c] = pd.NaT if c == end_col else float("nan")
    write_table(dev, PROCESSED_ROOT, name)
    write_table(test, LOCKED_ROOT, f"{name}__TEST")
    return {"panel": name, "dev_rows": len(dev), "test_rows": len(test), "boundary_purged_targets": n_purged}


def _log_access(panel: str, allowed: bool, reason: str) -> None:
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    new = not ACCESS_LOG.exists()
    with open(ACCESS_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "user", "panel", "allowed", "reason"])
        try:
            user = getpass.getuser()
        except Exception:  # noqa: BLE001
            user = "unknown"
        w.writerow([datetime.now().isoformat(timespec="seconds"), user, panel, allowed, reason])


def load_panel(name: str, part: str = "dev", unlock_reason: str | None = None) -> pd.DataFrame:
    """Load a processed panel. part='dev' (default) or 'test' (locked)."""
    if part == "dev":
        return read_table(PROCESSED_ROOT, name)
    if part != "test":
        raise ValueError("part must be 'dev' or 'test'")
    ok = os.environ.get("REGUARD_UNLOCK_TEST") == "1" and bool(unlock_reason)
    _log_access(name, ok, unlock_reason or "(no reason given)")
    if not ok:
        raise TestLockedError(
            "The final test period is locked until Phase 9. To unlock (once, after pre-registration), "
            "set REGUARD_UNLOCK_TEST=1 and pass unlock_reason='...'. This attempt was logged."
        )
    return read_table(LOCKED_ROOT, f"{name}__TEST")


# ---------------------------------------------------------------------------
# Phase 9: combined panels and test-period windows
# ---------------------------------------------------------------------------
def full_panel(name: str, unlock_reason: str | None, pseudo_end: str | None = None) -> pd.DataFrame:
    """Development + locked test rows (requires the logged unlock), or, with pseudo_end, development rows only
    (pseudo-test used to check the Phase 9 code without touching the test)."""
    dev = load_panel(name)
    if pseudo_end is not None:
        return dev[dev["date"] <= pd.Timestamp(pseudo_end)].copy()
    test = load_panel(name, part="test", unlock_reason=unlock_reason)
    return pd.concat([dev, test], ignore_index=True).sort_values(["date", "asset"]).reset_index(drop=True)
