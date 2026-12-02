"""Alpaca Market DATA adapter (alpaca-py). Read-only: this module never imports Alpaca's trading
client, so nothing in this repo can place an order, paper or live.

Free Basic plan: real-time IEX bars; SIP bars only older than 15 minutes.
Keys come from the environment (.env): ALPACA_API_KEY, ALPACA_SECRET_KEY (data-only keys are enough).
"""
from __future__ import annotations

import os
from datetime import date, datetime

import polars as pl

from tradebot.data.schema import BAR_COLUMNS, NEWS_COLUMNS, SPLIT_COLUMNS, conform, empty


def _load_dotenv(path: str | None = None) -> None:
    """Load KEY=VALUE lines from .env (current directory, then the repo root) without overriding the environment."""
    from pathlib import Path

    candidates = [Path(path)] if path else [Path(".env"), Path(__file__).resolve().parents[4] / ".env"]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        return


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def bars_frame_from_alpaca(pdf, symbol: str | None) -> pl.DataFrame:
    """Convert alpaca-py BarSet.df (MultiIndex symbol, timestamp) to the canonical layout."""
    if pdf is None or len(pdf) == 0:
        return empty(BAR_COLUMNS)
    pdf = pdf.reset_index()
    df = pl.from_pandas(pdf)
    df = df.rename({"timestamp": "ts"})
    if "symbol" not in df.columns and symbol is not None:
        df = df.with_columns(pl.lit(symbol).alias("symbol"))
    df = df.with_columns(pl.col("ts").dt.convert_time_zone("UTC").dt.cast_time_unit("us"))
    return conform(df, BAR_COLUMNS).sort("symbol", "ts")


class AlpacaSource:
    name = "alpaca"

    def __init__(self, api_key: str, secret_key: str, feed: str = "iex"):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.historical.corporate_actions import CorporateActionsClient
        from alpaca.data.historical.news import NewsClient

        self.bars = StockHistoricalDataClient(api_key, secret_key)
        self.news = NewsClient(api_key, secret_key)
        self.corp = CorporateActionsClient(api_key, secret_key)
        self.feed = feed

    @classmethod
    def from_env(cls, feed: str = "iex") -> "AlpacaSource":
        _load_dotenv()
        key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (see .env.example).")
        return cls(key, secret, feed)

    def fetch_bars(self, symbols, start, end, feed: str | None = None):
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        feed = feed or self.feed
        req = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP if feed == "sip" else DataFeed.IEX,
        )
        res = self.bars.get_stock_bars(req)
        return bars_frame_from_alpaca(res.df, None)

    def _corporate(self, symbols, start, end, types):
        from alpaca.data.requests import CorporateActionsRequest

        req = CorporateActionsRequest(symbols=list(symbols), types=types, start=start.date(), end=end.date())
        res = self.corp.get_corporate_actions(req)
        return getattr(res, "data", res) or {}

    def fetch_splits(self, symbols, start, end):
        from alpaca.data.enums import CorporateActionsType as T

        data = self._corporate(symbols, start, end, [T.FORWARD_SPLIT, T.REVERSE_SPLIT])
        rows = []
        for key in ("forward_splits", "reverse_splits"):
            for item in data.get(key, []) or []:
                d = item if isinstance(item, dict) else item.model_dump()
                rows.append({"symbol": d["symbol"], "ex_date": _as_date(d["ex_date"]), "ratio": float(d["new_rate"]) / float(d["old_rate"])})
        return conform(pl.DataFrame(rows), SPLIT_COLUMNS) if rows else empty(SPLIT_COLUMNS)

    def fetch_news(self, symbols, start, end):
        from alpaca.data.requests import NewsRequest

        want = set(symbols)
        req = NewsRequest(symbols=",".join(symbols), start=start, end=end, include_content=False, limit=None)
        res = self.news.get_news(req)
        items = (getattr(res, "data", None) or {}).get("news", []) if not isinstance(res, dict) else res.get("news", [])
        rows = []
        for n in items:
            d = n if isinstance(n, dict) else n.model_dump()
            for sym in d.get("symbols") or []:
                if sym not in want:
                    continue
                rows.append({"id": int(d["id"]), "symbol": sym, "created_at": d["created_at"], "headline": d.get("headline") or "",
                             "summary": d.get("summary") or "", "source": d.get("source") or ""})
        if not rows:
            return empty(NEWS_COLUMNS)
        df = pl.DataFrame(rows).with_columns(pl.col("created_at").dt.convert_time_zone("UTC").dt.cast_time_unit("us"))
        return conform(df, NEWS_COLUMNS)
