"""Cash/position accounting with explicit invariants.

Identity checked every bar:
  equity == initial_cash + realized_trading_pnl + unrealized_pnl - fees
where slippage is already inside fill prices (and also tracked separately for reporting).
"""
from __future__ import annotations

import numpy as np


class AccountingError(AssertionError):
    pass


class Portfolio:
    def __init__(self, n: int, cash: float):
        self.initial = float(cash)
        self.cash = float(cash)
        self.pos = np.zeros(n)
        self.cost_basis = np.zeros(n)  # signed cash spent to build the open position (incl. slippage)
        self.realized = 0.0
        self.fees = 0.0
        self.slippage = 0.0
        self.traded_notional = 0.0

    def apply_fill(self, i: int, qty: float, price: float, fee: float, slip_per_share: float) -> None:
        if qty == 0:
            return
        old = self.pos[i]
        new = old + qty
        self.cash -= qty * price + fee
        self.fees += fee
        self.slippage += abs(qty) * slip_per_share
        self.traded_notional += abs(qty) * price
        if old == 0 or np.sign(old) == np.sign(qty):  # opening / adding
            self.cost_basis[i] += qty * price
        else:
            closed = min(abs(qty), abs(old))
            avg = self.cost_basis[i] / old
            self.realized += closed * np.sign(old) * (price - avg)
            self.cost_basis[i] -= closed * np.sign(old) * avg
            if abs(qty) > abs(old):  # flipped through zero
                rem = new
                self.cost_basis[i] = rem * price
        self.pos[i] = new
        if abs(self.pos[i]) < 1e-12:
            self.pos[i] = 0.0
            self.cost_basis[i] = 0.0

    def equity(self, prices: np.ndarray) -> float:
        return float(self.cash + np.sum(self.pos * np.nan_to_num(prices)))

    def unrealized(self, prices: np.ndarray) -> float:
        return float(np.sum(self.pos * np.nan_to_num(prices) - self.cost_basis))

    def check(self, prices: np.ndarray, tol: float = 1e-6) -> None:
        eq = self.equity(prices)
        ident = self.initial + self.realized + self.unrealized(prices) - self.fees
        if abs(eq - ident) > tol * max(1.0, abs(self.initial)):
            raise AccountingError(f"equity {eq:.6f} != identity {ident:.6f}")
        if not np.all(np.isfinite(self.pos)) or not np.isfinite(self.cash):
            raise AccountingError("non-finite state")
