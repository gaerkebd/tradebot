"""Regular minute panel: every symbol on every expected minute of its sessions.

Missing minutes are filled from the PAST only (last close carried forward, zero volume),
so row offsets equal time offsets and nothing ever reads ahead.
"""
from __future__ import annotations

import polars as pl

from tradebot.data.calendar import minute_grid


def to_panel(bars: pl.DataFrame, sess: pl.DataFrame) -> pl.DataFrame:
    """bars: one or more symbols from the clean store. Returns a filled, sorted panel."""
    grid = minute_grid(sess).select("ts", "session", "minute_of_session", "session_minutes")
    grid = grid.join(sess.select("session", "close_ts", "half_day"), on="session", how="left")
    parts = []
    for (sym,), b in bars.partition_by("symbol", as_dict=True, maintain_order=True).items():
        first = b["session"].min()
        g = grid.filter(pl.col("session") >= first).with_columns(pl.lit(sym).alias("symbol"))
        cols = ["ts", "open", "high", "low", "close", "volume", "vwap", "trade_count"]
        p = g.join(b.select(cols), on="ts", how="left").sort("ts")
        p = p.with_columns(pl.col("close").is_null().alias("filled"))
        p = p.with_columns(pl.col("close").forward_fill())
        p = p.with_columns(
            pl.col("open").fill_null(pl.col("close")),
            pl.col("high").fill_null(pl.col("close")),
            pl.col("low").fill_null(pl.col("close")),
            pl.col("vwap").fill_null(pl.col("close")),
            pl.col("volume").fill_null(0.0),
            pl.col("trade_count").fill_null(0.0),
        ).filter(pl.col("close").is_not_null())
        parts.append(p)
    if not parts:
        return pl.DataFrame()
    cols = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "close_ts", "half_day",
            "open", "high", "low", "close", "volume", "vwap", "trade_count", "filled"]
    return pl.concat([p.select(cols) for p in parts]).sort("symbol", "ts")
