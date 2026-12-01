"""Parquet storage, chunk manifest and data snapshots.

Layout
  data/raw/bars/<SYM>/<YYYY-MM>.parquet        one ingest chunk, exactly as received
  data/raw/news/<SYM>/<YYYY-MM>.parquet
  data/raw/daily/<SYM>.parquet
  data/raw/splits.parquet, dividends.parquet
  data/raw/_manifest.json                      finished chunks -> rows, sha256
  data/clean/bars/symbol=<SYM>/year=<Y>/data.parquet
  data/clean/splits.parquet, news.parquet, news_labels.parquet
  data/clean/_snapshot.json                    content hash of every clean file
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from tradebot.data.schema import BAR_COLUMNS, empty


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_parquet_atomic(df: pl.DataFrame, path: Path | str) -> str:
    """Write via a temp file + rename so a crash never leaves a half-written file. Returns sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.write_parquet(tmp, compression="zstd", statistics=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return sha256_file(path)


class Manifest:
    """Records finished ingest chunks so a backfill can stop and resume safely."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.entries: dict[str, dict] = {}
        if self.path.exists():
            self.entries = json.loads(self.path.read_text())

    def done(self, key: str) -> bool:
        e = self.entries.get(key)
        return bool(e and e.get("complete"))

    def record(self, key: str, rows: int, sha: str, complete: bool) -> None:
        self.entries[key] = {
            "rows": rows,
            "sha256": sha,
            "complete": complete,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, indent=1, sort_keys=True))
        os.replace(tmp, self.path)


# ------------------------------------------------------------------ clean store
def clean_bar_path(clean_root: Path | str, symbol: str, year: int) -> Path:
    return Path(clean_root) / "bars" / f"symbol={symbol}" / f"year={year}" / "data.parquet"


def read_clean_bars(
    clean_root: Path | str,
    symbols: list[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    root = Path(clean_root) / "bars"
    files = sorted(root.glob("symbol=*/year=*/data.parquet"))
    if symbols is not None:
        want = {f"symbol={s}" for s in symbols}
        files = [f for f in files if f.parent.parent.name in want]
    if not files:
        return empty(BAR_COLUMNS)
    lf = pl.scan_parquet(files)
    if start is not None:
        lf = lf.filter(pl.col("ts") >= start)
    if end is not None:
        lf = lf.filter(pl.col("ts") < end)
    return lf.collect().sort("symbol", "ts")


def read_optional(path: Path | str, schema: dict) -> pl.DataFrame:
    p = Path(path)
    return pl.read_parquet(p) if p.exists() else empty(schema)


# ------------------------------------------------------------------ snapshots
def snapshot(clean_root: Path | str) -> dict:
    """Content hash over every clean parquet file (path + sha256), order independent."""
    root = Path(clean_root)
    files = sorted(p for p in root.rglob("*.parquet"))
    entries = {str(p.relative_to(root)): sha256_file(p) for p in files}
    blob = json.dumps(entries, sort_keys=True).encode()
    return {"hash": hashlib.sha256(blob).hexdigest()[:16], "files": entries}


def write_snapshot(clean_root: Path | str, snapshots_dir: Path | str) -> str:
    snap = snapshot(clean_root)
    snap["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(snapshots_dir).mkdir(parents=True, exist_ok=True)
    (Path(snapshots_dir) / f"{snap['hash']}.json").write_text(json.dumps(snap, indent=1))
    (Path(clean_root) / "_snapshot.json").write_text(json.dumps(snap, indent=1))
    return snap["hash"]


def verify_snapshot(clean_root: Path | str) -> tuple[bool, str, list[str]]:
    """Re-hash the clean store and compare with the recorded manifest. Returns ok, hash, problems."""
    path = Path(clean_root) / "_snapshot.json"
    if not path.exists():
        return False, "", ["no _snapshot.json; run `make clean-data`"]
    recorded = json.loads(path.read_text())
    now = snapshot(clean_root)
    problems = []
    for f, h in recorded["files"].items():
        if f not in now["files"]:
            problems.append(f"missing: {f}")
        elif now["files"][f] != h:
            problems.append(f"changed: {f}")
    for f in now["files"]:
        if f not in recorded["files"]:
            problems.append(f"unrecorded: {f}")
    return (not problems and now["hash"] == recorded["hash"]), recorded["hash"], problems


def current_snapshot_hash(clean_root: Path | str) -> str:
    path = Path(clean_root) / "_snapshot.json"
    return json.loads(path.read_text())["hash"] if path.exists() else "none"
