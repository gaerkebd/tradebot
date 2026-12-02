"""Where minute bars come from: the live API, or an offline replay of a fake market."""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from tradebot.data.net import RateLimiter, with_retries
from tradebot.data.schema import BAR_COLUMNS, empty


class LivePoller:
    """Asks the market-data API for the bars of the most recent minutes (one request for all symbols).

    Re-requests a short overlap each time so bars that arrived late are picked up and corrected.
    """

    live = True

    def __init__(self, source, symbols: list[str], overlap_minutes: int = 5, per_min: int = 150, max_retries: int = 4):
        self.src, self.symbols, self.overlap = source, symbols, overlap_minutes
        self.limiter, self.max_retries = RateLimiter(per_min), max_retries

    def begin_session(self, open_ts: datetime, close_ts: datetime) -> None:
        self.open_ts = open_ts

    def bars_at(self, m: datetime) -> pl.DataFrame:
        start = max(self.open_ts, m - timedelta(minutes=self.overlap))
        self.limiter.acquire()
        df = with_retries(lambda: self.src.fetch_bars(self.symbols, start, m + timedelta(minutes=1)), self.max_retries)
        return df if df.height else empty(BAR_COLUMNS)


class ReplayPoller:
    """Serves a whole session's bars minute by minute from a source that already has them (synthetic)."""

    live = False

    def __init__(self, source, symbols: list[str]):
        self.src, self.symbols = source, symbols
        self._by_ts: dict = {}

    def begin_session(self, open_ts: datetime, close_ts: datetime) -> None:
        df = self.src.fetch_bars(self.symbols, open_ts, close_ts)
        self.session_bars = df
        self._by_ts = {k[0]: v for k, v in df.partition_by("ts", as_dict=True).items()} if df.height else {}

    def bars_at(self, m: datetime) -> pl.DataFrame:
        return self._by_ts.get(m, empty(BAR_COLUMNS))
