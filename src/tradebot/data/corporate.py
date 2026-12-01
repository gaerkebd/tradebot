"""Point-in-time split adjustment.

Prices are FORWARD-adjusted: on and after a split's ex-date, prices are multiplied by the
cumulative split ratio so the series stays continuous with its own past. This uses only
information known on each date (a split is public by its ex-date), unlike the usual
back-adjustment, which rewrites old prices with knowledge of future splits.

Ratios are what features use; the simulator always trades RAW prices and share counts.
"""
from __future__ import annotations

import polars as pl


def split_factors(splits: pl.DataFrame) -> pl.DataFrame:
    """Cumulative factor per (symbol, ex_date), effective from ex_date onward."""
    if splits.is_empty():
        return pl.DataFrame(schema={"symbol": pl.String, "ex_date": pl.Date, "factor": pl.Float64})
    return (
        splits.sort("symbol", "ex_date")
        .with_columns(pl.col("ratio").cum_prod().over("symbol").alias("factor"))
        .select("symbol", "ex_date", "factor")
    )


def forward_adjust(bars: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    """Add adj_open/high/low/close/vwap and adj_volume. Requires a `session` (Date) column."""
    f = split_factors(splits)
    out = bars.sort("ts")
    if f.is_empty():
        out = out.with_columns(pl.lit(1.0).alias("factor"))
    else:
        out = out.join_asof(
            f.sort("ex_date").rename({"ex_date": "session"}), on="session", by="symbol", strategy="backward", check_sortedness=False
        ).with_columns(pl.col("factor").fill_null(1.0))
    out = out.with_columns(
        *[(pl.col(c) * pl.col("factor")).alias(f"adj_{c}") for c in ["open", "high", "low", "close", "vwap"]],
        (pl.col("volume") / pl.col("factor")).alias("adj_volume"),
    )
    return out.sort("symbol", "ts")
