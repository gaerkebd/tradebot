"""Training targets. These look FORWARD by design and are never used as features.

Decision at the close of bar t (time ts+1m); the earliest fill is the OPEN of bar t+1.
  fwd_ret   = log(close[t+h] / open[t+1]), same session only
  y_net     = fwd_ret - flat round-trip cost
  y_tb      = triple barrier: +1 if +k*sigma is touched first, -1 if -k*sigma first
              (both in one bar counts as -1, conservatively), 0 if time runs out
  label_end = close time of bar t+h (used to purge overlapping training rows)
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl


def add_labels(df: pl.DataFrame, horizon: int, cost_bps: float, barrier_k: float) -> pl.DataFrame:
    h = horizon
    df = df.sort("ts")
    entry = pl.col("adj_open").shift(-1).over("session")
    exit_ = pl.col("adj_close").shift(-h).over("session")
    df = df.with_columns(
        entry.alias("_entry"),
        (exit_ / entry).log().alias("fwd_ret"),
        (pl.col("ts").shift(-h).over("session") + pl.duration(minutes=1)).alias("label_end"),
    ).with_columns((pl.col("fwd_ret") - cost_bps / 1e4).alias("y_net"))
    hi = np.column_stack([df.select(pl.col("adj_high").shift(-j).over("session")).to_series().to_numpy() for j in range(1, h + 1)])
    lo = np.column_stack([df.select(pl.col("adj_low").shift(-j).over("session")).to_series().to_numpy() for j in range(1, h + 1)])
    e = df["_entry"].to_numpy()
    sig = df["rv_60"].to_numpy() if "rv_60" in df.columns else np.full(df.height, np.nan)
    w = barrier_k * sig * math.sqrt(h)
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.log(hi / e[:, None]) >= w[:, None]
        dn = np.log(lo / e[:, None]) <= -w[:, None]
    hit = up | dn
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    rows = np.arange(df.height)
    tb = np.zeros(df.height)
    has = first >= 0
    tb[has] = np.where(dn[rows[has], first[has]], -1.0, 1.0)
    valid = np.isfinite(e) & np.isfinite(w) & (w > 0) & np.isfinite(hi[:, -1]) & np.isfinite(lo[:, -1])
    tb[~valid] = np.nan
    return df.with_columns(pl.Series("y_tb", tb).fill_nan(None)).drop("_entry")


LABEL_COLS = ["fwd_ret", "y_net", "y_tb", "label_end"]
