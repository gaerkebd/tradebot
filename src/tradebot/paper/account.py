"""One paper account = one strategy's simulated money. No broker, no network, no real orders.

Per bar (the same rules the old backtester used, now applied one minute at a time as bars arrive):
  1. FILL   orders decided at the close of the PREVIOUS minute fill at THIS bar's open (same session
            only), capped at `participation_cap` x bar volume, with half-spread + impact slippage and
            SEC/FINRA fees on sells. A pending order that missed its minute (outage) simply expires.
  2. MARK   equity at this bar's close, accounting-identity check, daily loss stop.
  3. DECIDE the strategy sees data up to and including this bar; the risk layer clips its targets;
            the flatten window / halt force targets to zero.
  4. CLOSE  at the session's last bar anything still open is closed at that close (flagged forced).
            Nothing is ever held overnight.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable

import numpy as np

from tradebot.risk.limits import RiskManager
from tradebot.sim.costs import CostModel
from tradebot.sim.portfolio import Portfolio


@dataclass
class Tick:
    """One minute of market state for the account's symbols (aligned arrays, length N)."""

    ts: datetime  # bar start
    session: date
    open: np.ndarray
    close: np.ndarray
    volume: np.ndarray  # already scaled to consolidated volume
    sigma: np.ndarray  # per-minute vol for impact (nan allowed)
    minutes_to_close: int  # bars remaining after this one
    last_bar: bool


@dataclass
class OrderRec:
    symbol: str
    decision_ts: int
    fill_ts: int
    qty_requested: float
    qty_filled: float
    ref_price: float
    fill_price: float
    slippage: float
    fee: float
    status: str  # filled | partial | unfilled | forced
    forced: bool = False


@dataclass
class StepOut:
    orders: list[OrderRec] = field(default_factory=list)
    equity: float = 0.0
    cash: float = 0.0
    gross: float = 0.0
    n_pos: int = 0
    # set when the strategy was consulted and the clipped target differs from the position
    target: np.ndarray | None = None
    pos_before: np.ndarray | None = None
    halted: bool = False


class PaperAccount:
    def __init__(self, name: str, symbols: list[str], is_etf: np.ndarray, sim_cfg, initial_cash: float | None = None,
                 flatten_minutes: int | None = None):
        self.name, self.symbols, self.cfg = name, list(symbols), sim_cfg
        self.N = len(symbols)
        self.pf = Portfolio(self.N, initial_cash if initial_cash is not None else sim_cfg.initial_cash)
        self.costs = CostModel(sim_cfg.costs, is_etf)
        self.risk = RiskManager(sim_cfg.risk, sim_cfg.allow_short, sim_cfg.fractional_shares)
        self.flatten_minutes = sim_cfg.risk.flatten_minutes_before_close if flatten_minutes is None else flatten_minutes
        self.pending = np.zeros(self.N)
        self.pending_ts: int | None = None
        self.session: date | None = None
        self.sod = self.pf.initial
        self.halted = False
        self.halts = 0

    # ------------------------------------------------------------------ state
    def to_state(self) -> dict:
        sym = self.symbols
        return {
            "cash": self.pf.cash, "initial": self.pf.initial, "realized": self.pf.realized, "fees": self.pf.fees,
            "slippage": self.pf.slippage, "traded_notional": self.pf.traded_notional,
            "pos": {s: float(q) for s, q in zip(sym, self.pf.pos) if q != 0},
            "cost_basis": {s: float(q) for s, q in zip(sym, self.pf.cost_basis) if q != 0},
            "pending": {s: float(q) for s, q in zip(sym, self.pending) if q != 0},
            "pending_ts": self.pending_ts, "sod": self.sod, "halted": self.halted, "halts": self.halts,
        }

    def load_state(self, st: dict, session: date) -> None:
        idx = {s: i for i, s in enumerate(self.symbols)}
        pf = self.pf
        pf.cash, pf.initial, pf.realized, pf.fees = st["cash"], st["initial"], st["realized"], st["fees"]
        pf.slippage, pf.traded_notional = st["slippage"], st["traded_notional"]
        pf.pos[:], pf.cost_basis[:], self.pending[:] = 0.0, 0.0, 0.0
        for key, arr in (("pos", pf.pos), ("cost_basis", pf.cost_basis), ("pending", self.pending)):
            for s, q in st[key].items():
                if s in idx:
                    arr[idx[s]] = q
        self.pending_ts, self.sod, self.halted, self.halts = st["pending_ts"], st["sod"], st["halted"], st.get("halts", 0)
        self.session = session

    # ------------------------------------------------------------------ one minute
    def step(self, tick: Tick, decide: Callable[[np.ndarray, float], np.ndarray | None] | None) -> StepOut:
        out = StepOut()
        t_now = int(tick.ts.timestamp())
        pf, N = self.pf, self.N
        idx = np.arange(N)
        px_close = tick.close
        if self.session != tick.session:
            if self.session is not None and np.any(pf.pos != 0):  # crash leftover from an earlier session
                self._close_all(tick, out, t_now, np.where(np.isfinite(tick.open), tick.open, 0.0))
            self.sod, self.halted, self.session = pf.equity(np.nan_to_num(tick.open)), False, tick.session
            self.pending[:] = 0.0
            self.pending_ts = None
        # 1. FILL at this bar's open
        if self.pending_ts == t_now - 60 and np.any(self.pending != 0):
            lim = self.cfg.costs.participation_cap * tick.volume
            q = np.sign(self.pending) * np.minimum(np.abs(self.pending), lim)
            if not self.cfg.fractional_shares:
                q = np.trunc(q)
            px = tick.open
            ok = (q != 0) & np.isfinite(px)
            fill_px = np.full(N, np.nan)
            slip = np.zeros(N)
            fee = np.zeros(N)
            if ok.any():
                ii = idx[ok]
                slip[ok] = self.costs.slippage_per_share(ii, px[ok], q[ok], tick.volume[ok], tick.sigma[ok])
                fill_px[ok] = px[ok] + np.sign(q[ok]) * slip[ok]
                fee[ok] = self.costs.fees(q[ok], fill_px[ok])
                for i in ii:
                    pf.apply_fill(int(i), float(q[i]), float(fill_px[i]), float(fee[i]), float(slip[i]))
            for i in idx[self.pending != 0]:
                filled = float(q[i]) if ok[i] else 0.0
                status = "unfilled" if filled == 0 else ("filled" if abs(filled - self.pending[i]) < 1e-9 else "partial")
                out.orders.append(OrderRec(self.symbols[i], t_now - 60, t_now, float(self.pending[i]), filled,
                                           float(px[i]) if np.isfinite(px[i]) else float("nan"),
                                           float(fill_px[i]) if ok[i] else float("nan"), float(slip[i]), float(fee[i]), status))
        self.pending[:] = 0.0
        self.pending_ts = None
        # 2. MARK
        eq = pf.equity(px_close)
        pf.check(px_close)
        if not self.halted and self.risk.daily_loss_breached(eq, self.sod):
            self.halted = True
            self.halts += 1
            self.risk.rejections["halted"] += 1
        # 3. DECIDE (orders fill at the next minute's open)
        if not tick.last_bar and decide is not None:
            if self.halted or tick.minutes_to_close < self.flatten_minutes:
                target = np.zeros(N)
            else:
                raw = decide(pf.pos.copy(), eq)
                target = pf.pos.copy() if raw is None else self.risk.clip(raw, np.where(np.isfinite(px_close), px_close, np.inf), eq)
            self.pending = target - pf.pos
            self.pending_ts = t_now
            if np.any(target != pf.pos):
                out.target, out.pos_before = target, pf.pos.copy()
        # 4. CLOSE leftovers at the session's last bar
        if tick.last_bar and np.any(pf.pos != 0):
            self._close_all(tick, out, t_now, px_close)
            eq = pf.equity(px_close)
            pf.check(px_close)
        out.equity, out.cash = eq, pf.cash
        out.gross = float(np.sum(np.abs(pf.pos) * np.nan_to_num(px_close)))
        out.n_pos = int(np.sum(pf.pos != 0))
        out.halted = self.halted
        return out

    def _close_all(self, tick: Tick, out: StepOut, t_now: int, px: np.ndarray) -> None:
        pf = self.pf
        for i in np.nonzero(pf.pos != 0)[0]:
            qty = -pf.pos[i]
            if not np.isfinite(px[i]) or px[i] <= 0:
                continue
            vol = max(float(tick.volume[i]), 1.0)
            slip = float(self.costs.slippage_per_share(np.array([i]), np.array([px[i]]), np.array([qty]), np.array([vol]), np.array([tick.sigma[i]]))[0])
            fpx = float(px[i] + np.sign(qty) * slip)
            fee = float(self.costs.fees(np.array([qty]), np.array([fpx]))[0])
            pf.apply_fill(int(i), float(qty), fpx, fee, slip)
            out.orders.append(OrderRec(self.symbols[i], t_now, t_now, float(qty), float(qty), float(px[i]), fpx, slip, fee, "forced", True))
