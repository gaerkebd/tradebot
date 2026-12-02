"""Market data sources share one interface so the paper trader never knows which one it uses."""
from __future__ import annotations

from datetime import datetime
from typing import Protocol

import polars as pl


class MarketSource(Protocol):
    name: str

    def fetch_bars(self, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        """Raw (unadjusted) 1-minute bars with start <= ts < end for all symbols, BAR_COLUMNS layout."""

    def fetch_splits(self, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        """Split events, SPLIT_COLUMNS layout."""

    def fetch_news(self, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        """News headlines, NEWS_COLUMNS layout (one row per article x symbol)."""


def get_source(name: str, cfg) -> MarketSource:
    if name == "alpaca":
        from tradebot.data.sources.alpaca import AlpacaSource

        return AlpacaSource.from_env(feed=cfg.paper.feed)
    if name == "synthetic":
        from tradebot.data.sources.synthetic import SyntheticSource

        return SyntheticSource(cfg.paper.synthetic, cfg.universe)
    raise ValueError(f"unknown source {name!r}")
