"""Event-driven minute simulator.

Per bar t (all symbols, in timestamp order):
  1. FILL   orders decided at the close of bar t-1 fill at the OPEN of bar t (same session only),
            capped at `participation_cap` x bar volume, with slippage + fees.
  2. MARK   portfolio at the close of bar t; check accounting identity; daily loss stop.
  3. DECIDE strategy sees data up to and including bar t and returns target shares;
            risk layer clips; flatten window / halt force targets to zero.
  4. CLOSE  at a session's last bar, any leftover position is closed at that bar's close
            (market-on-close, flagged `forced`). Nothing is ever held overnight.
The same CostModel, RiskManager and Portfolio are used by the Gymnasium env and, later, paper trading.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from tradebot.risk.limits import RiskManager
from tradebot.sim.costs import CostModel
from tradebot.sim.portfolio import Portfolio


@dataclass
class MarketArrays:
    symbols: list[str]
    ts: np.ndarray  # (T,) datetime64[us]
    session_id: np.ndarray  # (T,) int
    minutes_to_close: np.ndarray  # (T,) int, bars remaining after this one
    open: np.ndarray  # (T, N)
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    sigma: np.ndarray  # (T, N) per-minute vol for impact (rv_60), may contain nan
    is_etf: np.ndarray  # (N,)
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # other (T, N) matrices, e.g. features/signals
    session_dates: np.ndarray | None = None  # (T,) session date of each bar

    @property
    def T(self) -> int:
        return len(self.ts)

    @property
    def N(self) -> int:
        return len(self.symbols)

    @property
    def last_bar(self) -> np.ndarray:
        return np.r_[self.session_id[1:] != self.session_id[:-1], True]


def arrays_from_frame(df: pl.DataFrame, is_etf_fn, extra_cols: list[str] | None = None) -> MarketArrays:
    """Pivot a long (symbol, ts, ...) frame (features or panel) into aligned (T, N) matrices."""
    extra_cols = extra_cols or []
    symbols = sorted(df["symbol"].unique().to_list())
    times = df.select("ts", "session", "minute_of_session", "session_minutes").unique(subset=["ts"]).sort("ts")
    T, N = times.height, len(symbols)
    sym_idx = pl.DataFrame({"symbol": symbols, "_si": np.arange(N, dtype=np.int64)})
    keyed = (
        df.select("ts", "symbol")
        .with_row_index("_row")
        .join(times.select("ts").with_row_index("_ti"), on="ts", how="left")
        .join(sym_idx, on="symbol", how="left")
        .sort("_row")
    )
    ti = keyed["_ti"].to_numpy().astype(np.int64)
    si = keyed["_si"].to_numpy().astype(np.int64)

    def mat(col: str, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=float)
        if col in df.columns:
            m[ti, si] = df[col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        return m

    sess = times["session"].to_numpy()
    _, session_id = np.unique(sess, return_inverse=True)
    mtc = (times["session_minutes"] - times["minute_of_session"] - 1).to_numpy()
    sigma = mat("rv_60")
    if "rv_15" in df.columns:
        s15 = mat("rv_15")
        sigma = np.where(np.isnan(sigma), s15, sigma)
    return MarketArrays(
        symbols=symbols,
        ts=times["ts"].to_numpy(),
        session_id=session_id.astype(int),
        minutes_to_close=mtc.astype(int),
        open=mat("open"),
        high=mat("high"),
        low=mat("low"),
        close=mat("close"),
        volume=np.nan_to_num(mat("volume", 0.0), nan=0.0),
        sigma=sigma,
        is_etf=np.array([bool(is_etf_fn(s)) for s in symbols]),
        extra={c: mat(c) for c in extra_cols},
        session_dates=sess,
    )


@dataclass
class View:
    """What a strategy may see at decision time: bar t and everything before it."""

    t: int
    m: MarketArrays
    pos: np.ndarray
    equity: float

    def close(self) -> np.ndarray:
        return self.m.close[self.t]

    def history(self, name: str, lookback: int) -> np.ndarray:
        src = self.m.extra[name] if name in self.m.extra else getattr(self.m, name)
        return src[max(0, self.t - lookback + 1) : self.t + 1]

    def row(self, name: str) -> np.ndarray:
        src = self.m.extra[name] if name in self.m.extra else getattr(self.m, name)
        return src[self.t]


@dataclass
class SimResult:
    equity: np.ndarray  # (T,) equity at each bar close
    session_equity: np.ndarray  # equity at each session close
    session_start_equity: np.ndarray
    fills: pl.DataFrame
    stats: dict


class Simulator:
    def __init__(self, sim_cfg, m: MarketArrays):
        self.cfg = sim_cfg
        self.m = m
        self.costs = CostModel(sim_cfg.costs, m.is_etf)
        self.risk = RiskManager(sim_cfg.risk, sim_cfg.allow_short, sim_cfg.fractional_shares)

    def run(self, strategy, check_every: int = 1) -> SimResult:
        m, cfg = self.m, self.cfg
        T, N = m.T, m.N
        pf = Portfolio(N, cfg.initial_cash)
        pending = np.zeros(N)
        pending_from = -1
        equity = np.zeros(T)
        last_bar = m.last_bar
        flatten_win = m.minutes_to_close < cfg.risk.flatten_minutes_before_close
        cap = cfg.costs.participation_cap
        fills: list[tuple] = []
        sess_eq, sess_start = [], []
        sod = pf.initial
        halted = False
        halts = forced = overnight = 0
        idx = np.arange(N)
        for t in range(T):
            if t > 0 and m.session_id[t] != m.session_id[t - 1]:
                sod, halted = equity[t - 1], False
                pending[:] = 0.0  # nothing carries overnight
            if t == 0 or m.session_id[t] != m.session_id[t - 1]:
                sess_start.append(sod)
            # 1. FILL at this bar's open
            if pending_from == t - 1 and np.any(pending != 0):
                vol = m.volume[t]
                lim = cap * vol
                q = np.sign(pending) * np.minimum(np.abs(pending), lim)
                if not cfg.fractional_shares:
                    q = np.trunc(q)
                px = m.open[t]
                ok = (q != 0) & np.isfinite(px)
                if ok.any():
                    ii = idx[ok]
                    slip = self.costs.slippage_per_share(ii, px[ok], q[ok], vol[ok], m.sigma[t, ok])
                    fill_px = px[ok] + np.sign(q[ok]) * slip
                    fee = self.costs.fees(q[ok], fill_px)
                    for k, i in enumerate(ii):
                        pf.apply_fill(int(i), float(q[i]), float(fill_px[k]), float(fee[k]), float(slip[k]))
                        fills.append((t - 1, t, int(i), float(q[i]), float(fill_px[k]), float(slip[k]), float(fee[k]), False))
            pending[:] = 0.0
            # 2. MARK
            px_close = m.close[t]
            eq = pf.equity(px_close)
            if check_every and t % check_every == 0:
                pf.check(px_close)
            if not halted and self.risk.daily_loss_breached(eq, sod):
                halted = True
                halts += 1
                self.risk.rejections["halted"] += 1
            # 3. DECIDE (orders fill at t+1 open)
            if not last_bar[t]:
                if halted or flatten_win[t]:
                    target = np.zeros(N)
                else:
                    raw = strategy.on_bar(View(t, m, pf.pos.copy(), eq))
                    target = pf.pos.copy() if raw is None else self.risk.clip(raw, np.where(np.isfinite(px_close), px_close, np.inf), eq)
                pending = target - pf.pos
                pending_from = t
            # 4. CLOSE leftovers at the session's last bar
            if last_bar[t] and np.any(pf.pos != 0):
                for i in idx[pf.pos != 0]:
                    qty = -pf.pos[i]
                    slip = float(self.costs.slippage_per_share(np.array([i]), np.array([px_close[i]]), np.array([qty]), np.array([max(m.volume[t, i], 1.0)]), np.array([m.sigma[t, i]]))[0])
                    fpx = float(px_close[i] + np.sign(qty) * slip)
                    fee = float(self.costs.fees(np.array([qty]), np.array([fpx]))[0])
                    pf.apply_fill(int(i), float(qty), fpx, fee, slip)
                    fills.append((t, t, int(i), float(qty), fpx, slip, fee, True))
                    forced += 1
                eq = pf.equity(px_close)
                pf.check(px_close)
            if last_bar[t]:
                if np.any(pf.pos != 0):
                    overnight += 1
                sess_eq.append(eq)
            equity[t] = eq
        fills_df = pl.DataFrame(
            fills,
            schema={"t_decision": pl.Int64, "t_fill": pl.Int64, "i": pl.Int64, "qty": pl.Float64, "price": pl.Float64, "slip": pl.Float64, "fee": pl.Float64, "forced": pl.Boolean},
            orient="row",
        )
        stats = {
            "final_equity": float(equity[-1]) if T else pf.initial,
            "net_pnl": float(equity[-1] - pf.initial) if T else 0.0,
            "fees": pf.fees,
            "slippage": pf.slippage,
            "traded_notional": pf.traded_notional,
            "fills": len(fills),
            "forced_closes": forced,
            "overnight_positions": overnight,
            "halts": halts,
            "risk": dict(self.risk.rejections),
        }
        return SimResult(equity, np.array(sess_eq), np.array(sess_start), fills_df, stats)
