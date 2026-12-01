"""Gymnasium environment for later RL work (Stable-Baselines3). One symbol, one session per episode.

Same cost model, risk limits and accounting as the event-driven simulator:
action at bar t's close -> fill at bar t+1's open with slippage and fees -> mark at t+1's close.
Reward = change in equity (as a fraction of starting cash) minus a drawdown penalty.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tradebot.risk.limits import RiskManager
from tradebot.sim.costs import CostModel
from tradebot.sim.engine import MarketArrays
from tradebot.sim.portfolio import Portfolio


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, m: MarketArrays, sim_cfg, symbol_index: int = 0, dd_penalty: float = 0.1):
        super().__init__()
        assert features.shape[0] == m.T
        self.X = np.nan_to_num(features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.m, self.cfg, self.j, self.dd_penalty = m, sim_cfg, symbol_index, dd_penalty
        self.costs = CostModel(sim_cfg.costs, m.is_etf)
        self.risk = RiskManager(sim_cfg.risk, sim_cfg.allow_short, sim_cfg.fractional_shares)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.X.shape[1] + 1,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)  # 0 flat, 1 long, 2 short
        starts = np.r_[0, np.nonzero(m.session_id[1:] != m.session_id[:-1])[0] + 1]
        ends = np.r_[starts[1:] - 1, m.T - 1]
        self.sessions = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a > 30]
        self.flatten = m.minutes_to_close < sim_cfg.risk.flatten_minutes_before_close
        self.t = 0
        self.end = 0
        self.pf: Portfolio | None = None

    def _obs(self) -> np.ndarray:
        pos_flag = np.float32(np.sign(self.pf.pos[self.j]) if self.pf is not None else 0.0)
        return np.r_[self.X[self.t], pos_flag].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        k = int(self.np_random.integers(0, len(self.sessions))) if options is None or "session" not in options else int(options["session"])
        self.t, self.end = self.sessions[k]
        self.pf = Portfolio(self.m.N, self.cfg.initial_cash)
        self.peak = self.pf.initial
        self.prev_eq = self.pf.initial
        return self._obs(), {"t": self.t}

    def _fill(self, t_fill: int, qty: float, px: float, forced: bool = False) -> None:
        j = self.j
        if qty == 0 or not np.isfinite(px):
            return
        vol = max(self.m.volume[t_fill, j], 1.0)
        if not forced:
            lim = self.cfg.costs.participation_cap * self.m.volume[t_fill, j]
            qty = float(np.sign(qty) * min(abs(qty), lim))
            if not self.cfg.fractional_shares:
                qty = float(np.trunc(qty))
            if qty == 0:
                return
        slip = float(self.costs.slippage_per_share(np.array([j]), np.array([px]), np.array([qty]), np.array([vol]), np.array([self.m.sigma[t_fill, j]]))[0])
        fpx = px + np.sign(qty) * slip
        fee = float(self.costs.fees(np.array([qty]), np.array([fpx]))[0])
        self.pf.apply_fill(j, qty, fpx, fee, slip)

    def step(self, action):
        assert self.action_space.contains(action)
        j, t = self.j, self.t
        px = self.m.close[t, j]
        side = {0: 0.0, 1: 1.0, 2: -1.0}[int(action)]
        if self.flatten[t]:
            side = 0.0
        eq = self.pf.equity(self.m.close[t])
        want = np.zeros(self.m.N)
        if np.isfinite(px) and px > 0:
            want[j] = side * self.cfg.risk.max_position_frac * eq / px
        target = self.risk.clip(want, np.where(np.isfinite(self.m.close[t]), self.m.close[t], np.inf), eq)
        self._fill(t + 1, float(target[j] - self.pf.pos[j]), float(self.m.open[t + 1, j]))
        self.t = t + 1
        terminated = self.t >= self.end
        if terminated and self.pf.pos[j] != 0:
            self._fill(self.t, -float(self.pf.pos[j]), float(self.m.close[self.t, j]), forced=True)
        eq = self.pf.equity(self.m.close[self.t])
        self.pf.check(self.m.close[self.t])
        dd_before = self.peak - self.prev_eq
        self.peak = max(self.peak, eq)
        dd_after = self.peak - eq
        reward = (eq - self.prev_eq) / self.pf.initial - self.dd_penalty * max(0.0, dd_after - dd_before) / self.pf.initial
        self.prev_eq = eq
        return self._obs(), float(reward), bool(terminated), False, {"equity": eq, "position": float(self.pf.pos[j])}
