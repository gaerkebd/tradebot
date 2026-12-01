"""Execution cost model: half-spread + square-root impact, regulatory fees, commissions."""
from __future__ import annotations

import numpy as np


class CostModel:
    def __init__(self, costs, is_etf: np.ndarray):
        self.c = costs
        self.half_spread = np.where(is_etf, costs.half_spread_bps_etf, costs.half_spread_bps_stock) / 1e4

    def slippage_per_share(self, i: np.ndarray, price: np.ndarray, qty: np.ndarray, bar_volume: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Adverse price move per share (always >= 0): half spread + impact * sigma * sqrt(participation)."""
        part = np.divide(np.abs(qty), bar_volume, out=np.zeros_like(price, dtype=float), where=bar_volume > 0)
        sig = np.nan_to_num(sigma, nan=0.0)
        frac = self.half_spread[i] + self.c.impact_coef * sig * np.sqrt(part)
        return price * frac * self.c.slippage_multiplier

    def fees(self, qty: np.ndarray, price: np.ndarray) -> np.ndarray:
        """Commission on all shares; SEC fee + FINRA TAF on sells (qty < 0)."""
        shares = np.abs(qty)
        sells = qty < 0
        sec = np.where(sells, shares * price * self.c.sec_fee_per_million / 1e6, 0.0)
        taf = np.where(sells, np.minimum(shares * self.c.taf_per_share, self.c.taf_max_per_trade), 0.0)
        return shares * self.c.commission_per_share + sec + taf
