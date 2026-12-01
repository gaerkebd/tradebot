"""Resumable, rate-limited ingestion into the raw store, then validation into the clean store.

The backfill and the daily update are the same code: chunks already marked complete in the
manifest are skipped, so re-running only fetches what is new (or the still-open month).
"""
from __future__ import annotations

import json
import logging
import random
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import polars as pl

from tradebot.data.calendar import attach_session, last_completed_session, minute_grid, sessions
from tradebot.data.schema import BAR_COLUMNS, DIVIDEND_COLUMNS, NEWS_COLUMNS, SPLIT_COLUMNS, conform, empty
from tradebot.data.store import Manifest, clean_bar_path, write_parquet_atomic, write_snapshot
from tradebot.data.validate import validate_symbol

log = logging.getLogger("tradebot.ingest")


class RateLimiter:
    """Sliding-window limiter: at most `per_min` calls in any 60-second window."""

    def __init__(self, per_min: int, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.per_min, self.clock, self.sleep = per_min, clock, sleep
        self.calls: deque[float] = deque()

    def acquire(self, n: int = 1) -> None:
        for _ in range(n):
            while True:
                now = self.clock()
                while self.calls and now - self.calls[0] >= 60.0:
                    self.calls.popleft()
                if len(self.calls) < self.per_min:
                    self.calls.append(now)
                    break
                self.sleep(60.0 - (now - self.calls[0]) + 0.01)


def with_retries(fn: Callable, max_retries: int, sleep: Callable[[float], None] = time.sleep, base: float = 1.0):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (KeyboardInterrupt, TypeError, ValueError):
            raise
        except Exception as e:  # network / 429 / 5xx
            if attempt == max_retries:
                raise
            wait = base * (2**attempt) + random.uniform(0, base)
            log.warning("retry %d/%d after %s: %s", attempt + 1, max_retries, type(e).__name__, str(e)[:200])
            sleep(wait)


def month_chunks(start: date, end_excl: date) -> list[tuple[date, date]]:
    out, cur = [], date(start.year, start.month, 1)
    while cur < end_excl:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        out.append((max(cur, start), min(nxt, end_excl)))
        cur = nxt
    return out


def _utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def resolve_range(cfg, synthetic: bool) -> tuple[date, date]:
    if synthetic:
        s = date.fromisoformat(cfg.data.synthetic.start)
        e = date.fromisoformat(cfg.data.synthetic.end) + timedelta(days=1)
        return s, e
    s = date.fromisoformat(cfg.data.start)
    e = date.fromisoformat(cfg.data.end) + timedelta(days=1) if cfg.data.end else last_completed_session() + timedelta(days=1)
    return s, e


def ingest(cfg, source, symbols: list[str], start: date, end_excl: date, news: bool = True, progress: bool = True) -> dict:
    """Fetch bars (+ daily, corporate actions, news) for symbols into data/raw. Returns stats."""
    raw = Path(cfg.data.paths.raw)
    manifest = Manifest(raw / "_manifest.json")
    limiter = RateLimiter(cfg.data.rate_limit_per_min)
    last_final = last_completed_session() + timedelta(days=1)
    stats = {"chunks_fetched": 0, "chunks_skipped": 0, "rows": 0, "news_rows": 0}
    chunks = month_chunks(start, end_excl)
    total = len(symbols) * len(chunks)
    t0 = time.time()
    for i_sym, sym in enumerate(symbols):
        for (cs, ce) in chunks:
            for kind in (["bars", "news"] if news else ["bars"]):
                key = f"{kind}/{sym}/{cs:%Y-%m}"
                if manifest.done(key):
                    stats["chunks_skipped"] += 1
                    continue
                if source.calls_per_chunk:
                    limiter.acquire(source.calls_per_chunk if kind == "bars" else 1)
                fetch = source.fetch_bars if kind == "bars" else source.fetch_news
                df = with_retries(lambda: fetch(sym, _utc(cs), _utc(ce)), cfg.data.max_retries)
                sha = write_parquet_atomic(df, raw / kind / sym / f"{cs:%Y-%m}.parquet")
                month_end = date(cs.year + (cs.month == 12), cs.month % 12 + 1, 1)
                # final only if the chunk covers its whole calendar month and that month is over
                final = source.name == "synthetic" or (ce == month_end and month_end <= last_final)
                manifest.record(key, df.height, sha, complete=final)
                stats["chunks_fetched"] += 1
                stats["rows" if kind == "bars" else "news_rows"] += df.height
        if progress:
            done = (i_sym + 1) * len(chunks)
            log.info("%s done (%d/%d symbol-months, %.0fs)", sym, done, total, time.time() - t0)
    # daily bars + corporate actions: small, refetched every run
    for sym in symbols:
        if source.calls_per_chunk:
            limiter.acquire(1)
        d = with_retries(lambda: source.fetch_daily(sym, _utc(date.fromisoformat(cfg.data.daily_start)), _utc(end_excl)), cfg.data.max_retries)
        write_parquet_atomic(d, raw / "daily" / f"{sym}.parquet")
    lo = _utc(date.fromisoformat(cfg.data.daily_start))
    splits = with_retries(lambda: source.fetch_splits(symbols, lo, _utc(end_excl)), cfg.data.max_retries)
    divs = with_retries(lambda: source.fetch_dividends(symbols, lo, _utc(end_excl)), cfg.data.max_retries)
    write_parquet_atomic(conform(splits, SPLIT_COLUMNS), raw / "splits.parquet")
    write_parquet_atomic(conform(divs, DIVIDEND_COLUMNS), raw / "dividends.parquet")
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def _read_raw(raw: Path, kind: str, sym: str, schema: dict) -> pl.DataFrame:
    files = sorted((raw / kind / sym).glob("*.parquet"))
    if not files:
        return empty(schema)
    return pl.concat([conform(pl.read_parquet(f), schema) for f in files], how="vertical")


def build_clean(cfg, symbols: list[str], start: date, end_excl: date) -> dict:
    """Validate raw data and write the clean store + snapshot. Returns the validation report."""
    raw, clean = Path(cfg.data.paths.raw), Path(cfg.data.paths.clean)
    sess = sessions(start, end_excl - timedelta(days=1))
    grid_all = minute_grid(sess)
    splits = pl.read_parquet(raw / "splits.parquet") if (raw / "splits.parquet").exists() else empty(SPLIT_COLUMNS)
    divs = pl.read_parquet(raw / "dividends.parquet") if (raw / "dividends.parquet").exists() else empty(DIVIDEND_COLUMNS)
    report = {"symbols": {}, "hard_errors": 0, "coverage_failures": [], "start": str(start), "end_exclusive": str(end_excl)}
    for sym in symbols:
        df = _read_raw(raw, "bars", sym, BAR_COLUMNS)
        df = df.unique(subset=["symbol", "ts"], keep="last", maintain_order=False).sort("ts")
        n_before = df.height
        df = attach_session(df, sess)
        outside = n_before - df.height  # extended-hours bars dropped
        first_session = df["session"].min() if df.height else None
        grid = grid_all.filter(pl.col("session") >= first_session) if first_session else grid_all
        min_cov = cfg.data.validation.min_coverage_etf if cfg.universe.is_etf(sym) else cfg.data.validation.min_coverage_stock
        split_dates = set(splits.filter(pl.col("symbol") == sym)["ex_date"].to_list())
        rep = validate_symbol(df, grid, sym, min_cov, cfg.data.validation.jump_flag_pct, split_dates)
        rep.outside_session_rows = outside
        report["symbols"][sym] = rep.to_dict()
        if not rep.hard_ok:
            report["hard_errors"] += 1
            log.error("%s failed hard validation; not written to clean store", sym)
            continue
        if not rep.coverage_ok:
            report["coverage_failures"].append(sym)
        df = df.with_columns(pl.col("session").dt.year().alias("_year"))
        for (year,), part in df.partition_by("_year", as_dict=True).items():
            write_parquet_atomic(part.drop("_year").sort("ts"), clean_bar_path(clean, sym, int(year)))
    write_parquet_atomic(splits.filter(pl.col("symbol").is_in(symbols)).sort("symbol", "ex_date"), clean / "splits.parquet")
    write_parquet_atomic(divs.filter(pl.col("symbol").is_in(symbols)).sort("symbol", "ex_date"), clean / "dividends.parquet")
    news = pl.concat([_read_raw(raw, "news", s, NEWS_COLUMNS) for s in symbols], how="vertical")
    if news.height:
        lag = timedelta(seconds=cfg.data.news.available_lag_seconds)
        news = (
            news.unique(subset=["id", "symbol"], keep="first", maintain_order=False)
            .with_columns((pl.col("created_at") + lag).alias("available_at"))
            .sort("available_at", "id", "symbol")
        )
        write_parquet_atomic(news, clean / "news.parquet")
        report["news"] = {"rows": news.height, "first": str(news["created_at"].min()), "last": str(news["created_at"].max())}
    report["snapshot"] = write_snapshot(clean, cfg.data.paths.snapshots)
    (clean / "_validation.json").write_text(json.dumps(report, indent=1, default=str))
    return report
