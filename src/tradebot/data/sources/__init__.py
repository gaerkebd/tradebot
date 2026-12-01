"""Data sources share one interface so the ingester never knows which one it is using."""
from __future__ import annotations

from datetime import datetime
from typing import Protocol

import polars as pl


class MarketSource(Protocol):
    name: str
    calls_per_chunk: int  # rough API-call cost of one fetch_bars call, for rate limiting

    def fetch_bars(self, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        """Raw (unadjusted) 1-minute bars in [start, end), canonical BAR_COLUMNS layout."""

    def fetch_daily(self, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        """Raw daily bars, canonical BAR_COLUMNS layout."""

    def fetch_splits(self, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        """Split events, SPLIT_COLUMNS layout."""

    def fetch_dividends(self, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        """Cash dividends, DIVIDEND_COLUMNS layout."""

    def fetch_news(self, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        """News headlines, NEWS_COLUMNS layout (one row per article x symbol)."""


def get_source(name: str, cfg) -> MarketSource:
    if name == "alpaca":
        from tradebot.data.sources.alpaca import AlpacaSource

        return AlpacaSource.from_env(feed=cfg.data.feed)
    if name == "synthetic":
        from tradebot.data.sources.synthetic import SyntheticSource

        return SyntheticSource(cfg.data.synthetic, cfg.universe)
    raise ValueError(f"unknown source {name!r}")
