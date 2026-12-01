"""Deterministic synthetic market used for offline development and the readiness gate.

It mimics the properties that break naive pipelines: a market factor plus sector and
idiosyncratic noise, U-shaped intraday volatility and volume, overnight gaps, volatility
regimes, half days, missing minutes, a stock split, and news that moves prices only
AFTER it is published.

It also plants two small, known edges so the gate can run a *positive control*:
  * short-term momentum in single stocks (an EMA of recent idiosyncratic shocks), and
  * a post-publication drift in the direction of a headline's tone, and
  * end-of-day market momentum in ETFs: the last half hour drifts with the day's return so far
    (the published hedging-flow effect).
If the training loop cannot find these, it cannot be trusted to find real ones.
"""
from __future__ import annotations

import zlib
from datetime import datetime

import numpy as np
import polars as pl
from scipy.signal import lfilter

from tradebot.data.calendar import minute_grid, sessions
from tradebot.data.schema import BAR_COLUMNS, DIVIDEND_COLUMNS, NEWS_COLUMNS, SPLIT_COLUMNS, conform, empty

SIGMA_MIN = 0.012 / np.sqrt(390)  # ~1.2% daily vol spread over 390 minutes
MOMENTUM_KAPPA = 0.12
MOMENTUM_SPAN = 30
NEWS_DRIFT = 0.30  # x sigma per minute, times tone, for NEWS_MINUTES after publication
NEWS_MINUTES = 20
NEWS_LAG_MIN = 1
EOD_KAPPA = 0.06  # ETFs: last-30-minute drift = EOD_KAPPA x return from previous close to 15:30


def _u_shape(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    return 1.0 + 1.5 * np.exp(-k / 20.0) + 0.8 * np.exp(-(n - 1 - k) / 20.0)


class SyntheticSource:
    name = "synthetic"
    calls_per_chunk = 0

    def __init__(self, cfg, universe):
        self.cfg = cfg
        self.universe = universe
        self._bars: dict[str, pl.DataFrame] | None = None
        self._news: pl.DataFrame | None = None

    # ---------------------------------------------------------------- generation
    def _generate(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        sess = sessions(cfg.start, cfg.end)
        grid = minute_grid(sess)
        T = grid.height
        k = grid["minute_of_session"].to_numpy().astype(float)
        n = grid["session_minutes"].to_numpy().astype(float)
        sess_idx = grid["session"].rank("dense").to_numpy().astype(int) - 1
        first = np.r_[True, sess_idx[1:] != sess_idx[:-1]]
        n_sess = int(sess_idx.max()) + 1
        ts = grid["ts"]
        ts_ns = ts.dt.epoch("us").to_numpy()

        # volatility regime per session (log-AR(1)), U-shape within the day
        lv = np.zeros(n_sess)
        for i in range(1, n_sess):
            lv[i] = 0.9 * lv[i - 1] + rng.normal(0, 0.15)
        regime = np.exp(lv - lv.mean())[sess_idx]
        sig = SIGMA_MIN * _u_shape(k, n) / _u_shape(k, n).mean() * regime

        mkt = rng.standard_normal(T) * sig
        mkt_gap = rng.normal(0, 0.006, n_sess)
        sectors = {s: rng.standard_normal(T) * sig * 0.6 for s in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC"]}

        symbols = sorted(cfg.symbols)
        news_rows = []
        news_id = 1_000_000
        bars: dict[str, pl.DataFrame] = {}
        for sym in symbols:
            srng = np.random.default_rng([cfg.seed, zlib.crc32(sym.encode())])
            is_etf = self.universe.is_etf(sym)
            sector = self.universe.sector_of(sym) or (sym if sym in sectors else None)
            beta = 1.0 if sym == "SPY" else (1.2 if sym == "QQQ" else srng.uniform(0.8, 1.4))
            r = beta * mkt
            if sector and sector in sectors and sym != "SPY":
                r = r + (1.0 if sym == sector else 0.8) * sectors[sector]
            idio_scale = 0.25 if is_etf else 1.0
            eps = srng.standard_normal(T) * sig * idio_scale
            r = r + eps
            if not is_etf:
                # planted momentum: drift proportional to an EMA of past idiosyncratic shocks
                a = 2.0 / (MOMENTUM_SPAN + 1)
                ema = lfilter([a], [1, -(1 - a)], eps)
                r[1:] += MOMENTUM_KAPPA * ema[:-1]
            # news: Poisson arrivals, drift only after publication + lag
            n_news = srng.poisson((1.0 if is_etf else 3.0) * n_sess)
            pick = srng.integers(0, T, n_news)
            tones = srng.uniform(-1, 1, n_news)
            for p, tone in zip(pick, tones):
                start = p + NEWS_LAG_MIN
                end = min(start + NEWS_MINUTES, T)
                same = sess_idx[start:end] == sess_idx[min(start, T - 1)]
                r[start:end][same] += NEWS_DRIFT * tone * sig[start:end][same]
                created = int(ts_ns[p]) + int(srng.integers(0, 60)) * 1_000_000  # within the bar
                news_id += 1
                news_rows.append(
                    {
                        "id": news_id,
                        "symbol": sym,
                        "created_at": created,
                        "headline": f"{sym}: synthetic story {news_id} (tone {tone:+.2f})",
                        "summary": "synthetic",
                        "source": "synthetic",
                    }
                )
            gap = beta * mkt_gap + srng.normal(0, 0.004 * idio_scale, n_sess)
            if is_etf:
                starts = np.nonzero(first)[0]
                for si, a in enumerate(starts):
                    nmin = int(n[a])
                    dec = a + nmin - 30  # bars a .. dec-1 are known at the 15:30 decision
                    r_day = (gap[si] if si > 0 else 0.0) + r[a:dec].sum()
                    r[dec : a + nmin] += EOD_KAPPA * r_day / 30.0
            logp = np.cumsum(r)
            # add overnight gaps at session starts
            gap_series = np.zeros(T)
            gap_series[first] = gap[sess_idx[first]]
            gap_series[0] = 0.0
            logp = logp + np.cumsum(gap_series)
            p0 = srng.uniform(40, 400)
            close = p0 * np.exp(logp - logp[0])
            # open = close minus this bar's own return, so overnight gaps sit between the
            # previous close and the session's first open (as in real data)
            open_ = close * np.exp(-r) * np.exp(srng.normal(0, 0.1, T) * sig)
            hi = np.maximum(open_, close) * np.exp(np.abs(srng.normal(0, 0.5, T)) * sig)
            lo = np.minimum(open_, close) * np.exp(-np.abs(srng.normal(0, 0.5, T)) * sig)
            base_vol = srng.uniform(2e3, 2e4) * (5 if is_etf else 1)
            vol = np.round(base_vol * _u_shape(k, n) * np.exp(srng.normal(0, 0.5, T)) * (1 + np.abs(r) / sig * 0.3))
            df = pl.DataFrame(
                {
                    "symbol": sym,
                    "ts": ts,
                    "open": open_,
                    "high": hi,
                    "low": lo,
                    "close": close,
                    "volume": vol.astype(float),
                    "vwap": (hi + lo + close) / 3.0,
                    "trade_count": np.maximum(1.0, np.round(vol / 100.0)),
                }
            )
            split = cfg.split
            if split is not None and split.symbol == sym:
                d = datetime.fromisoformat(split.date).date()
                after = pl.col("ts").dt.convert_time_zone("America/New_York").dt.date() >= d
                df = df.with_columns(
                    *[pl.when(after).then(pl.col(c) / split.ratio).otherwise(pl.col(c)).alias(c) for c in ["open", "high", "low", "close", "vwap"]],
                    pl.when(after).then(pl.col("volume") * split.ratio).otherwise(pl.col("volume")).alias("volume"),
                )
            # missing minutes (never the first or last bar of a session)
            keep = srng.random(T) >= cfg.missing_minute_rate
            keep |= first
            keep |= np.r_[first[1:], True]
            bars[sym] = conform(df.filter(pl.Series(keep)), BAR_COLUMNS)
        self._bars = bars
        if news_rows:
            news = pl.DataFrame(news_rows).with_columns(pl.col("created_at").cast(pl.Datetime("us", "UTC")))
            self._news = conform(news, NEWS_COLUMNS).sort("created_at")
        else:
            self._news = empty(NEWS_COLUMNS)

    def _ensure(self):
        if self._bars is None:
            self._generate()

    # ---------------------------------------------------------------- interface
    @staticmethod
    def _slice(df: pl.DataFrame, col: str, start: datetime, end: datetime) -> pl.DataFrame:
        return df.filter((pl.col(col) >= start) & (pl.col(col) < end))

    def fetch_bars(self, symbol, start, end):
        self._ensure()
        if symbol not in self._bars:
            return empty(BAR_COLUMNS)
        return self._slice(self._bars[symbol], "ts", start, end)

    def fetch_daily(self, symbol, start, end):
        m = self.fetch_bars(symbol, start, end)
        if m.is_empty():
            return empty(BAR_COLUMNS)
        d = (
            m.with_columns(pl.col("ts").dt.convert_time_zone("America/New_York").dt.date().alias("_d"))
            .group_by("symbol", "_d")
            .agg(
                pl.col("ts").min(),
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
                ((pl.col("vwap") * pl.col("volume")).sum() / pl.col("volume").sum()).alias("vwap"),
                pl.col("trade_count").sum(),
            )
            .sort("ts")
        )
        return conform(d, BAR_COLUMNS)

    def fetch_splits(self, symbols, start, end):
        s = self.cfg.split
        if s is None or s.symbol not in symbols:
            return empty(SPLIT_COLUMNS)
        d = datetime.fromisoformat(s.date)
        if not (start.date() <= d.date() < end.date()):
            return empty(SPLIT_COLUMNS)
        return conform(pl.DataFrame({"symbol": [s.symbol], "ex_date": [d.date()], "ratio": [s.ratio]}), SPLIT_COLUMNS)

    def fetch_dividends(self, symbols, start, end):
        return empty(DIVIDEND_COLUMNS)

    def fetch_news(self, symbol, start, end):
        self._ensure()
        return self._slice(self._news.filter(pl.col("symbol") == symbol), "created_at", start, end)


def tone_from_headline(headline: str) -> float | None:
    """Ground-truth tone embedded in synthetic headlines (used by the synthetic labeler)."""
    if "(tone " not in headline:
        return None
    return float(headline.rsplit("(tone ", 1)[1].rstrip(")"))
