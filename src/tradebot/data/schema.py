"""Canonical column schemas. Raw and clean bars share one layout."""
from __future__ import annotations

import polars as pl

TS = pl.Datetime("us", "UTC")

BAR_COLUMNS: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "ts": TS,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "vwap": pl.Float64,
    "trade_count": pl.Float64,
}

SPLIT_COLUMNS: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "ex_date": pl.Date,
    "ratio": pl.Float64,  # new shares per old share; 10.0 = 10-for-1, 0.1 = 1-for-10 reverse
}

DIVIDEND_COLUMNS: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "ex_date": pl.Date,
    "rate": pl.Float64,
}

NEWS_COLUMNS: dict[str, pl.DataType] = {
    "id": pl.Int64,
    "symbol": pl.String,
    "created_at": TS,
    "headline": pl.String,
    "summary": pl.String,
    "source": pl.String,
}

LABEL_COLUMNS: dict[str, pl.DataType] = {
    "id": pl.Int64,
    "sentiment": pl.Float64,
    "event_type": pl.String,
    "relevance": pl.Float64,
    "model": pl.String,
    "prompt_version": pl.String,
}


def empty(columns: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=columns)


def conform(df: pl.DataFrame, columns: dict[str, pl.DataType]) -> pl.DataFrame:
    """Select + cast to the canonical layout; missing optional columns become null."""
    exprs = []
    for name, dtype in columns.items():
        if name in df.columns:
            exprs.append(pl.col(name).cast(dtype))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(name))
    return df.select(exprs)
