"""Training data = the paper trader's own finalized sessions (features + forward labels)."""
from __future__ import annotations

import json
from datetime import date

import polars as pl

from tradebot.paper.finalize import current_version_hash


def usable_sessions(cfg) -> list[date]:
    """Finalized sessions whose rows were built with the CURRENT feature code and label settings."""
    p = cfg.paths.dataset / "_manifest.json"
    if not p.exists():
        return []
    want = current_version_hash(cfg)
    m = json.loads(p.read_text())
    return sorted(date.fromisoformat(s) for s, v in m.items() if v["version_hash"] == want and (cfg.paths.dataset / f"session={s}.parquet").exists())


def load_dataset(cfg, sessions: list[date], stride: int = 1, columns: list[str] | None = None) -> pl.DataFrame:
    files = [cfg.paths.dataset / f"session={s}.parquet" for s in sessions]
    if not files:
        return pl.DataFrame()
    lf = pl.scan_parquet(files)
    if stride > 1:
        lf = lf.filter(pl.col("minute_of_session") % stride == 0)
    if columns:
        lf = lf.select(columns)
    return lf.collect()
