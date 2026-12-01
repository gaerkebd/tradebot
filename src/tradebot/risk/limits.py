"""Hard risk limits. The model proposes; this layer disposes. Nothing downstream can override it."""
from __future__ import annotations

import numpy as np


class RiskManager:
    def __init__(self, risk, allow_short: bool, fractional: bool):
        self.r, self.allow_short, self.fractional = risk, allow_short, fractional
        self.rejections: dict[str, int] = {"short_blocked": 0, "position_clipped": 0, "gross_scaled": 0, "halted": 0}

    def clip(self, target: np.ndarray, price: np.ndarray, equity: float) -> np.ndarray:
        t = np.nan_to_num(np.asarray(target, dtype=float), nan=0.0)
        if not self.allow_short:
            neg = t < 0
            self.rejections["short_blocked"] += int(neg.sum())
            t = np.where(neg, 0.0, t)
        cap = self.r.max_position_frac * max(equity, 0.0)
        notional = np.abs(t) * price
        over = notional > cap + 1e-9
        if over.any():
            self.rejections["position_clipped"] += int(over.sum())
            t = np.where(over, np.sign(t) * cap / price, t)
        gross = float(np.sum(np.abs(t) * price))
        gcap = self.r.max_gross_frac * max(equity, 0.0)
        if gross > gcap + 1e-9:
            self.rejections["gross_scaled"] += 1
            t = t * (gcap / gross)
        if not self.fractional:
            t = np.trunc(t)
        return t

    def daily_loss_breached(self, equity: float, start_of_day_equity: float) -> bool:
        return equity < start_of_day_equity * (1.0 - self.r.daily_loss_limit_frac)
