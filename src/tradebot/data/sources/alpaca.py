"""Alpaca Market Data adapter (alpaca-py). Free Basic plan: SIP history except the latest 15 minutes.

Keys come from the environment (.env): ALPACA_API_KEY, ALPACA_SECRET_KEY.
"""
from __future__ import annotations

import os
from datetime import date, datetime

import polars as pl

from tradebot.data.schema import (
    BAR_COLUMNS,
    DIVIDEND_COLUMNS,
    NEWS_COLUMNS,
    SPLIT_COLUMNS,
    conform,
    empty,
)


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def bars_frame_from_alpaca(pdf, symbol: str) -> pl.DataFrame:
    """Convert alpaca-py BarSet.df (MultiIndex symbol, timestamp) to the canonical layout."""
    if pdf is None or len(pdf) == 0:
        return empty(BAR_COLUMNS)
    pdf = pdf.reset_index()
    df = pl.from_pandas(pdf)
    df = df.rename({"timestamp": "ts"})
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit(symbol).alias("symbol"))
    df = df.with_columns(pl.col("ts").dt.convert_time_zone("UTC").dt.cast_time_unit("us"))
    return conform(df, BAR_COLUMNS).sort("ts")


class AlpacaSource:
    name = "alpaca"
    calls_per_chunk = 3  # one symbol-month of 1-min bars is ~2-3 pages of 10k

    def __init__(self, api_key: str, secret_key: str, feed: str = "sip"):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.historical.corporate_actions import CorporateActionsClient
        from alpaca.data.historical.news import NewsClient

        self.bars = StockHistoricalDataClient(api_key, secret_key)
        self.news = NewsClient(api_key, secret_key)
        self.corp = CorporateActionsClient(api_key, secret_key)
        self.feed = feed

    @classmethod
    def from_env(cls, feed: str = "sip") -> "AlpacaSource":
        _load_dotenv()
        key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (paper account keys work).")
        return cls(key, secret, feed)

    def _bars(self, symbol: str, start: datetime, end: datetime, minute: bool) -> pl.DataFrame:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute if minute else TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP if self.feed == "sip" else DataFeed.IEX,
        )
        res = self.bars.get_stock_bars(req)
        return bars_frame_from_alpaca(res.df, symbol)

    def fetch_bars(self, symbol, start, end):
        return self._bars(symbol, start, end, minute=True)

    def fetch_daily(self, symbol, start, end):
        return self._bars(symbol, start, end, minute=False)

    def _corporate(self, symbols, start, end, types):
        from alpaca.data.requests import CorporateActionsRequest

        req = CorporateActionsRequest(symbols=symbols, types=types, start=start.date(), end=end.date())
        res = self.corp.get_corporate_actions(req)
        data = getattr(res, "data", res) or {}
        return data

    def fetch_splits(self, symbols, start, end):
        from alpaca.data.enums import CorporateActionsType as T

        data = self._corporate(symbols, start, end, [T.FORWARD_SPLIT, T.REVERSE_SPLIT])
        rows = []
        for key in ("forward_splits", "reverse_splits"):
            for item in data.get(key, []) or []:
                d = item if isinstance(item, dict) else item.model_dump()
                rows.append({"symbol": d["symbol"], "ex_date": _as_date(d["ex_date"]), "ratio": float(d["new_rate"]) / float(d["old_rate"])})
        return conform(pl.DataFrame(rows), SPLIT_COLUMNS) if rows else empty(SPLIT_COLUMNS)

    def fetch_dividends(self, symbols, start, end):
        from alpaca.data.enums import CorporateActionsType as T

        data = self._corporate(symbols, start, end, [T.CASH_DIVIDEND])
        rows = []
        for item in data.get("cash_dividends", []) or []:
            d = item if isinstance(item, dict) else item.model_dump()
            rows.append({"symbol": d["symbol"], "ex_date": _as_date(d["ex_date"]), "rate": float(d["rate"])})
        return conform(pl.DataFrame(rows), DIVIDEND_COLUMNS) if rows else empty(DIVIDEND_COLUMNS)

    def fetch_news(self, symbol, start, end):
        from alpaca.data.requests import NewsRequest

        req = NewsRequest(symbols=symbol, start=start, end=end, include_content=False, limit=None)
        res = self.news.get_news(req)
        items = (getattr(res, "data", None) or {}).get("news", []) if not isinstance(res, dict) else res.get("news", [])
        rows = []
        for n in items:
            d = n if isinstance(n, dict) else n.model_dump()
            for sym in d.get("symbols") or [symbol]:
                if sym != symbol:
                    continue
                rows.append(
                    {
                        "id": int(d["id"]),
                        "symbol": sym,
                        "created_at": d["created_at"],
                        "headline": d.get("headline") or "",
                        "summary": d.get("summary") or "",
                        "source": d.get("source") or "",
                    }
                )
        if not rows:
            return empty(NEWS_COLUMNS)
        df = pl.DataFrame(rows).with_columns(
            pl.col("created_at").dt.convert_time_zone("UTC").dt.cast_time_unit("us")
        )
        return conform(df, NEWS_COLUMNS)
