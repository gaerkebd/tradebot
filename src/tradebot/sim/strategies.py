"""Strategies return TARGET SHARES per symbol from a View (bar t and earlier only)."""
from __future__ import annotations

import numpy as np


class NeverTrade:
    name = "never_trade"

    def on_bar(self, v):
        return np.zeros(v.m.N)


class HoldingSignal:
    """Enter when `entry[t, i]` is true (direction from `direction`), size by `size_frac` of equity,
    hold for `hold` bars, then exit unless re-signaled. Matrices are aligned (T, N) and computed
    only from information available at each row's decision time."""

    name = "holding_signal"

    def __init__(self, entry: np.ndarray, hold: int, size_frac: np.ndarray | float, direction: np.ndarray | float = 1.0):
        self.entry = entry
        self.hold = hold
        self.size = size_frac
        self.dir = direction
        self.expiry: np.ndarray | None = None
        self.side: np.ndarray | None = None
        self.frac: np.ndarray | None = None

    def on_bar(self, v):
        t, N = v.t, v.m.N
        if self.expiry is None:
            self.expiry = np.full(N, -1)
            self.side = np.zeros(N)
            self.shares = np.zeros(N)
        px = v.close()
        e = self.entry[t] & np.isfinite(px) & (px > 0)
        d = np.sign(self.dir[t] if isinstance(self.dir, np.ndarray) else np.full(N, self.dir))
        s = np.nan_to_num(self.size[t] if isinstance(self.size, np.ndarray) else np.full(N, self.size))
        was_active = self.expiry > t
        fresh = e & (~was_active | (d != self.side))  # new position: size it now, once
        safe_px = np.where(px > 0, px, 1.0)
        self.shares = np.where(fresh, d * s * v.equity / safe_px, self.shares)
        self.side = np.where(fresh, d, self.side)
        self.expiry = np.where(e, t + self.hold, self.expiry)  # re-signal extends the hold
        active = self.expiry > t
        return np.where(active, self.shares, 0.0)


def random_entries(T: int, N: int, p: float, seed: int, tradable: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.random((T, N)) < p
    return e & tradable if tradable is not None else e


class SessionHold:
    """Fully invested in one symbol from the first bar of each session until the flatten window."""

    name = "session_hold"

    def __init__(self, i: int, frac: float = 1.0):
        self.i, self.frac = i, frac

    def on_bar(self, v):
        tgt = np.zeros(v.m.N)
        px = v.close()[self.i]
        if np.isfinite(px) and px > 0:
            tgt[self.i] = self.frac * v.equity / px if v.pos[self.i] == 0 else v.pos[self.i]
        return tgt


class Scripted:
    """Return pre-scripted targets {t: array}; hold otherwise. Used by golden tests."""

    name = "scripted"

    def __init__(self, script: dict[int, np.ndarray]):
        self.script = script

    def on_bar(self, v):
        return self.script.get(v.t)
