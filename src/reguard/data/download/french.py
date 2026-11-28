"""Download Kenneth R. French Data Library zip files untouched.

Dataset names are checked against the live list (via pandas-datareader) when possible;
each zip is downloaded directly from the library's ftp folder and saved as-is.
"""

from __future__ import annotations

import time

import requests

from .common import log_download, raw_dir, retry

SOURCE = "french"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download; ReGuard-XM)"}


def available() -> set[str] | None:
    try:
        from pandas_datareader.famafrench import get_available_datasets

        return set(get_available_datasets())
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not read live dataset list: {type(exc).__name__}; using names from config)")
        return None


def download(names: list[str], day: str | None = None) -> dict:
    out_dir = raw_dir(SOURCE, day)
    live = available()
    ok, failed, skipped = [], [], []
    for i, name in enumerate(names, 1):
        path = out_dir / f"{name}_CSV.zip"
        if path.exists() and path.stat().st_size > 0:
            skipped.append(name)
            continue
        if live is not None and name not in live:
            note = "name not in live dataset list"
            close = sorted(n for n in live if name.split("_")[0].lower() in n.lower())[:8]
            if close:
                note += "; similar: " + ", ".join(close)
            print(f"  [{i}/{len(names)}] French {name}: {note}")
            log_download(SOURCE, name, None, "failed", note)
            failed.append(name)
            continue
        print(f"  [{i}/{len(names)}] French {name}")

        def get():
            r = requests.get(BASE.format(name=name), headers=HEADERS, timeout=60)
            r.raise_for_status()
            if not r.content.startswith(b"PK"):
                raise RuntimeError("response is not a zip file")
            return r.content

        try:
            content = retry(get, tries=3, wait=3.0, what=name)
            path.write_bytes(content)
            log_download(SOURCE, name, path, "ok")
            ok.append(name)
        except Exception as exc:  # noqa: BLE001
            log_download(SOURCE, name, None, "failed", f"{type(exc).__name__}: {exc}")
            failed.append(name)
        time.sleep(0.5)
    return {"ok": ok, "failed": failed, "skipped": skipped, "dir": str(out_dir)}
