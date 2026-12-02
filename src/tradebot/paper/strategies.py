"""Strategies turn the latest point-in-time features into TARGET SHARES per symbol.

A strategy sees a `Ctx` (bar t and earlier only) and returns an array of target shares aligned to
`ctx.symbols`, or None to hold. The risk layer clips whatever it returns. Strategies hold no
account state except small bookkeeping, which `get_state`/`set_state` persist across restarts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass
class Ctx:
    ts: datetime
    symbols: list[str]
    feats: dict[str, np.ndarray]  # feature name -> (N,) latest value (nan if unavailable)
    close: np.ndarray  # (N,) raw close of this bar
    pos: np.ndarray  # (N,) current shares
    equity: float
    minutes_to_close: int
    t: int  # minute counter within the process-wide stream, for hold timers

    def f(self, name: str) -> np.ndarray:
        return self.feats[name]


class Strategy:
    name = "strategy"
    kind = "base"
    flatten_minutes: int | None = None  # None: use risk.flatten_minutes_before_close
    last_score: np.ndarray | None = None  # optional per-symbol score logged with decisions

    def on_bar(self, ctx: Ctx) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def get_state(self) -> dict:
        return {}

    def set_state(self, st: dict) -> None:
        pass


class NeverTrade(Strategy):
    kind = "never_trade"

    def __init__(self, name: str, **_):
        self.name = name

    def on_bar(self, ctx):
        return np.zeros(len(ctx.symbols))


class SessionHold(Strategy):
    """Benchmark: invest `frac` of equity in one symbol from the first bar until the flatten window."""

    kind = "session_hold"

    def __init__(self, name: str, symbol: str = "SPY", frac: float = 0.2, **_):
        self.name, self.symbol, self.frac = name, symbol, frac

    def on_bar(self, ctx):
        tgt = np.zeros(len(ctx.symbols))
        if self.symbol not in ctx.symbols:
            return tgt
        i = ctx.symbols.index(self.symbol)
        px = ctx.close[i]
        if np.isfinite(px) and px > 0:
            tgt[i] = self.frac * ctx.equity / px if ctx.pos[i] == 0 else ctx.pos[i]
        return tgt


class EodMomentum(Strategy):
    """End-of-day ETF momentum: decide on the bar `decide_minutes_to_close` before the close, from the
    return since the previous close; enter at the next open; exit with the closing print (MOC).

    Evidence: Gao, Han, Li & Zhou (2018, JFE); Baltussen, Da, Lammers & Martens (2021, JFE).
    """

    kind = "eod_momentum"
    flatten_minutes = 0  # hold to the final bar; the account closes it at the close

    def __init__(self, name: str, symbols: list[str] | None = None, decide_minutes_to_close: int = 30,
                 position_frac: float = 0.2, entry_edge_bps: float = 1.0, allow_short: bool = False, **_):
        self.name, self.symbols = name, symbols
        self.at, self.frac, self.edge, self.allow_short = decide_minutes_to_close, position_frac, entry_edge_bps / 1e4, allow_short

    def on_bar(self, ctx):
        if ctx.minutes_to_close != self.at:
            return None
        r = np.nan_to_num(ctx.f("ret_since_close"))
        tgt = np.zeros(len(ctx.symbols))
        side = np.where(r > self.edge, 1.0, np.where(r < -self.edge, -1.0 if self.allow_short else 0.0, 0.0))
        ok = np.isfinite(ctx.close) & (ctx.close > 0)
        if self.symbols is not None:
            ok &= np.array([s in self.symbols for s in ctx.symbols])
        tgt[ok] = side[ok] * self.frac * ctx.equity / ctx.close[ok]
        self.last_score = r
        return tgt


class HoldTimer(Strategy):
    """Shared logic: enter on a signal, size once, hold `hold_minutes`, re-signal extends the hold."""

    def __init__(self, name: str, hold_minutes: int, size_frac: float):
        self.name, self.hold, self.size = name, hold_minutes, size_frac
        self.expiry: dict[str, int] = {}
        self.shares: dict[str, float] = {}

    def signal(self, ctx: Ctx) -> np.ndarray:  # (N,) bool entries (long)
        raise NotImplementedError

    def on_bar(self, ctx):
        e = self.signal(ctx) & np.isfinite(ctx.close) & (ctx.close > 0)
        tgt = np.zeros(len(ctx.symbols))
        for i, s in enumerate(ctx.symbols):
            active = self.expiry.get(s, -1) > ctx.t
            if e[i]:
                if not active:
                    self.shares[s] = self.size * ctx.equity / ctx.close[i]
                self.expiry[s] = ctx.t + self.hold
                active = True
            tgt[i] = self.shares.get(s, 0.0) if active else 0.0
        return tgt

    def get_state(self):
        return {"expiry": self.expiry, "shares": self.shares}

    def set_state(self, st):
        self.expiry, self.shares = dict(st.get("expiry", {})), dict(st.get("shares", {}))


class IntradayMomentum(HoldTimer):
    kind = "intraday_momentum"

    def __init__(self, name: str, threshold: float = 0.002, hold_minutes: int = 15, size_frac: float = 0.05, **_):
        super().__init__(name, hold_minutes, size_frac)
        self.threshold = threshold

    def signal(self, ctx):
        r = np.nan_to_num(ctx.f("ret_15"))
        self.last_score = r
        return r > self.threshold


class ModelStrategy(HoldTimer):
    """Trades a LightGBM model produced by the training pipeline: enter when the predicted net
    return beats `entry_edge_bps`, hold `hold_minutes`. Paper only; this is how a candidate model
    earns its track record."""

    kind = "model"

    def __init__(self, name: str, model_dir: str, entry_edge_bps: float = 2.0, hold_minutes: int = 15, size_frac: float = 0.05, **_):
        import json
        from pathlib import Path

        import lightgbm as lgb

        super().__init__(name, hold_minutes, size_frac)
        d = Path(model_dir)
        self.booster = lgb.Booster(model_file=str(d / "model.txt"))
        self.features: list[str] = json.loads((d / "meta.json").read_text())["features"]
        self.edge = entry_edge_bps / 1e4

    def signal(self, ctx):
        X = np.column_stack([ctx.f(c) for c in self.features]).astype(float)
        pred = np.full(len(ctx.symbols), np.nan)
        ok = ~np.isnan(X).all(axis=1)
        if ok.any():
            pred[ok] = self.booster.predict(X[ok])
        self.last_score = pred
        return np.nan_to_num(pred, nan=-1.0) > self.edge


def build_strategy(entry, cfg, model_dir: str | None = None) -> Strategy:
    p = dict(entry.params)
    kinds = {"never_trade": NeverTrade, "session_hold": SessionHold, "eod_momentum": EodMomentum,
             "intraday_momentum": IntradayMomentum}
    if entry.kind == "model":
        return ModelStrategy(entry.name, model_dir or p.pop("model_dir"), **p)
    if entry.kind not in kinds:
        raise ValueError(f"unknown strategy kind {entry.kind!r} for {entry.name!r}")
    if entry.kind == "eod_momentum":
        p.setdefault("allow_short", cfg.sim.allow_short)
    return kinds[entry.kind](entry.name, **p)
