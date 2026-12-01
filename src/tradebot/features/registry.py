"""Feature registry + leakage probe.

Every feature group declares its output columns and lookback, and is a pure function of a
single symbol's `Inputs`. Before any build, each group is PROBED: features are computed on
the full inputs and on inputs truncated at random cut points T (bars with ts <= T, news
available by T + 1 minute). Any value at ts <= T that differs means the group read the
future, and the registry refuses it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Callable

import numpy as np
import polars as pl


class LeakageError(RuntimeError):
    pass


@dataclass
class Inputs:
    """Everything one symbol's features may read."""

    panel: pl.DataFrame  # one symbol, filled minute panel with adj_* columns, sorted by ts
    market: pl.DataFrame  # ts -> market context columns (computed from ETF panels, point-in-time)
    news: pl.DataFrame  # labeled headlines for this symbol: available_at, sentiment, relevance
    sessions: pl.DataFrame
    sector: str | None = None

    def truncate(self, T) -> "Inputs":
        cut_news = T + timedelta(minutes=1)
        return replace(
            self,
            panel=self.panel.filter(pl.col("ts") <= T),
            market=self.market.filter(pl.col("ts") <= T),
            news=self.news.filter(pl.col("available_at") <= cut_news) if self.news.height else self.news,
        )


@dataclass
class FeatureGroup:
    name: str
    columns: list[str]
    lookback: str
    fn: Callable[[pl.DataFrame, Inputs], pl.DataFrame]
    version: int = 1


@dataclass
class Registry:
    groups: list[FeatureGroup] = field(default_factory=list)

    def add(self, group: FeatureGroup, probe_inputs: Inputs | None = None) -> None:
        if any(g.name == group.name for g in self.groups):
            raise ValueError(f"duplicate feature group {group.name}")
        if probe_inputs is not None:
            bad = probe(Registry(self.groups + [group]), probe_inputs, cuts=5, only=[group.name])
            if bad:
                raise LeakageError(f"feature group {group.name!r} reads the future: {bad[:3]}")
        self.groups.append(group)

    @property
    def columns(self) -> list[str]:
        return [c for g in self.groups for c in g.columns]

    def compute(self, inp: Inputs) -> pl.DataFrame:
        df = inp.panel
        for g in self.groups:
            df = g.fn(df, inp)
            missing = [c for c in g.columns if c not in df.columns]
            if missing:
                raise ValueError(f"group {g.name} did not produce {missing}")
        return df


def _cols_for(reg: Registry, only: list[str] | None) -> list[str]:
    return [c for g in reg.groups if only is None or g.name in only for c in g.columns]


def probe(reg: Registry, inp: Inputs, cuts: int = 5, seed: int = 0, only: list[str] | None = None,
          shuffle_future: bool = False) -> list[str]:
    """Return a list of 'column@T' that change when the future is removed (or shuffled)."""
    cols = _cols_for(reg, only)
    full = reg.compute(inp).select(["ts", *cols])
    ts = inp.panel["ts"]
    if ts.len() < 10:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.integers(int(ts.len() * 0.2), ts.len() - 1, size=cuts)
    bad: list[str] = []
    for i in idx:
        T = ts[int(i)]
        alt = _shuffled(inp, T, rng) if shuffle_future else inp.truncate(T)
        part = reg.compute(alt).select(["ts", *cols]).filter(pl.col("ts") <= T)
        ref = full.filter(pl.col("ts") <= T)
        if part.height != ref.height:
            bad.append(f"rows@{T}")
            continue
        for c in cols:
            a, b = ref[c].to_numpy().astype(float), part[c].to_numpy().astype(float)
            same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
            if not same.all():
                bad.append(f"{c}@{T}")
    return bad


def _shuffled(inp: Inputs, T, rng) -> Inputs:
    """Permute every value AFTER T (bars, market context, news contents). Nothing at or before T may change."""
    def perm(df: pl.DataFrame, tcol: str, skip: set[str]) -> pl.DataFrame:
        if df.height == 0:
            return df
        after = df.filter(pl.col(tcol) > T)
        if after.height < 2:
            return df
        order = rng.permutation(after.height)
        shuffled = after.with_columns([pl.Series(c, after[c].to_numpy()[order]) for c in after.columns if c not in skip])
        return pl.concat([df.filter(pl.col(tcol) <= T), shuffled]).sort(tcol)

    keys = {"ts", "symbol", "session", "minute_of_session", "session_minutes", "close_ts", "half_day"}
    news = inp.news
    if news.height:
        cut = T + timedelta(minutes=1)
        later = news.filter(pl.col("available_at") > cut)
        if later.height > 1:
            o = rng.permutation(later.height)
            later = later.with_columns(pl.Series("sentiment", later["sentiment"].to_numpy()[o]))
        news = pl.concat([news.filter(pl.col("available_at") <= cut), later]).sort("available_at")
    return replace(inp, panel=perm(inp.panel, "ts", keys), market=perm(inp.market, "ts", {"ts"}), news=news)
