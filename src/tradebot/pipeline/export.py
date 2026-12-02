"""Handoff bundle for the other two projects: everything the paper trader learned, as plain Parquet + a manifest.

  dataset.parquet   features + forward labels for every symbol-minute collected (training rows)
  trades.parquet    every paper round trip with the features seen at entry and the realized outcome
  decisions/orders/equity/bars/news .parquet   the raw experience, per strategy
  models/           trained candidate models (LightGBM text + meta.json)
  manifest.json     counts, date range, feature/label version hash, sha256 of every file
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from tradebot.data.store import sha256_file, write_parquet_atomic
from tradebot.paper.finalize import current_version_hash
from tradebot.pipeline.dataset import load_dataset, usable_sessions


def export_bundle(cfg, j, out_dir: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir else cfg.paths.exports / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    sess = usable_sessions(cfg)
    ds = load_dataset(cfg, sess)
    if ds.height:
        write_parquet_atomic(ds, out / "dataset.parquet")
        files["dataset.parquet"] = ds.height
    for name in ["trades", "decisions", "orders", "equity", "bars", "news"]:
        parts = sorted((cfg.paths.parquet / name).glob("session=*.parquet"))
        if parts:
            df = pl.concat([pl.read_parquet(p) for p in parts], how="diagonal_relaxed")
            write_parquet_atomic(df, out / f"{name}.parquet")
            files[f"{name}.parquet"] = df.height
    mdir = cfg.paths.models
    if mdir.exists():
        shutil.copytree(mdir, out / "models", dirs_exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "synthetic": cfg.synthetic_mode,
        "feed": "synthetic" if cfg.synthetic_mode else cfg.paper.feed, "version_hash": current_version_hash(cfg),
        "feature_version": cfg.paper.feature_version, "sessions": [str(s) for s in sess], "rows": files,
        "sha256": {p.name: sha256_file(p) for p in sorted(out.glob("*.parquet"))},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"dir": str(out), **{k: v for k, v in manifest.items() if k in ("sessions", "rows")}, "n_sessions": len(sess)}
