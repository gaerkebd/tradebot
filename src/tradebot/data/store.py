"""Small file helpers: atomic Parquet writes and content hashes."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import polars as pl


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
