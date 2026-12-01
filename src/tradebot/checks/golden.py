"""Golden simulator scenarios. Expected numbers are computed here by plain arithmetic,
independently of the engine, and compared to the cent (1e-6 dollars).

Market: 2 sessions x 10 one-minute bars. Symbol A (stock, 1 bp half spread), B (ETF, 0.5 bp).
With flatten_minutes_before_close = 5, decisions at bars 5..8 of a session must be flat.
"""
from __future__ import annotations

import numpy as np

from tradebot.config import Costs, Risk, SimCfg
from tradebot.sim.engine import MarketArrays, Simulator
from tradebot.sim.strategies import Scripted

T_SESSION = 10
SEC, TAF = 27.80, 0.000166


def base_cfg(**over) -> SimCfg:
    costs = Costs(half_spread_bps_etf=0.5, half_spread_bps_stock=1.0, impact_coef=0.0, participation_cap=0.05,
                  sec_fee_per_million=SEC, taf_per_share=TAF, taf_max_per_trade=8.30, commission_per_share=0.0)
    risk = Risk(max_position_frac=0.20, max_gross_frac=1.0, daily_loss_limit_frac=0.02, flatten_minutes_before_close=5)
    cfg = SimCfg(initial_cash=25_000, allow_short=False, fractional_shares=False, costs=costs, risk=risk)
    for k, v in over.items():
        if k in Costs.model_fields:
            setattr(cfg.costs, k, v)
        elif k in Risk.model_fields:
            setattr(cfg.risk, k, v)
        else:
            setattr(cfg, k, v)
    return cfg


def market(open_a=None, close_a=None, vol_a=None, sigma_a=0.0, sessions: int = 2) -> MarketArrays:
    T = T_SESSION * sessions
    o = np.full((T, 2), 100.0)
    c = np.full((T, 2), 100.0)
    v = np.full((T, 2), 1e6)
    for arr, src in ((o, open_a), (c, close_a), (v, vol_a)):
        if src:
            for t, val in src.items():
                arr[t, 0] = val
    sid = np.repeat(np.arange(sessions), T_SESSION)
    mtc = np.tile(np.arange(T_SESSION - 1, -1, -1), sessions)
    sig = np.zeros((T, 2))
    sig[:, 0] = sigma_a
    return MarketArrays(symbols=["A", "B"], ts=np.arange(T).astype("datetime64[m]").astype("datetime64[us]"), session_id=sid,
                        minutes_to_close=mtc, open=o, high=np.maximum(o, c), low=np.minimum(o, c), close=c, volume=v,
                        sigma=sig, is_etf=np.array([False, True]))


def tgt(a: float, b: float = 0.0) -> np.ndarray:
    return np.array([a, b], dtype=float)


def buy_px(p, bps=1.0):
    return p * (1 + bps / 1e4)


def sell_px(p, bps=1.0):
    return p * (1 - bps / 1e4)


def sell_fees(q, px):
    return q * px * SEC / 1e6 + min(q * TAF, 8.30)


def _run(cfg, m, script):
    return Simulator(cfg, m).run(Scripted(script))


def _fills(res):
    return [(r["t_decision"], r["t_fill"], r["i"], r["qty"], r["price"], r["forced"]) for r in res.fills.iter_rows(named=True)]


def scenarios() -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    # 1. round trip: buy 40 @ open[1]=100, sell @ open[4]=101
    m = market(open_a={t: 101.0 for t in range(4, 20)}, close_a={t: 101.0 for t in range(4, 20)})
    r = _run(base_cfg(), m, {0: tgt(40), 3: tgt(0)})
    bp, sp = buy_px(100.0), sell_px(101.0)
    exp = 25_000 - 40 * bp + 40 * sp - sell_fees(40, sp)
    f = _fills(r)
    add("round_trip_pnl", abs(r.equity[-1] - exp) < 1e-6 and len(f) == 2 and f[0][1] == 1 and f[1][1] == 4,
        f"equity {r.equity[-1]:.6f} vs {exp:.6f}")

    # 2. participation cap: volume 400 at bar 1 -> 20 shares, rest next bar
    r = _run(base_cfg(), market(vol_a={1: 400.0}), {0: tgt(40), 1: tgt(40)})
    q = [(x[1], x[3]) for x in _fills(r) if not x[5]]
    add("participation_cap", q[:2] == [(1, 20.0), (2, 20.0)], f"fills {q[:3]}")

    # 3. zero-volume bar: no fill, order re-issued fills on the next bar
    r = _run(base_cfg(), market(vol_a={1: 0.0}), {0: tgt(40), 1: tgt(40)})
    q = [(x[1], x[3]) for x in _fills(r) if not x[5]]
    add("zero_volume_no_fill", q[:1] == [(2, 40.0)], f"fills {q[:2]}")

    # 4. flatten window: held position is sold at bar 6 (decided at bar 5, 4 minutes left)
    r = _run(base_cfg(), market(), {0: tgt(40)})
    sells = [x for x in _fills(r) if x[3] < 0]
    add("eod_flatten", len(sells) == 1 and sells[0][0] == 5 and sells[0][1] == 6 and not sells[0][5], f"sells {sells}")

    # 5. forced market-on-close when the flatten order cannot fill (no volume)
    r = _run(base_cfg(), market(vol_a={t: 0.0 for t in range(6, 10)}), {0: tgt(40)})
    forced = [x for x in _fills(r) if x[5]]
    exp_px = sell_px(100.0)
    add("forced_moc", len(forced) == 1 and forced[0][1] == 9 and abs(forced[0][4] - exp_px) < 1e-9 and r.stats["overnight_positions"] == 0,
        f"forced {forced}")

    # 6. nothing carries overnight: an order decided late is never filled next session
    r = _run(base_cfg(flatten_minutes_before_close=0), market(), {8: tgt(40)})
    nxt = [x for x in _fills(r) if x[1] >= T_SESSION]
    add("no_overnight_carry", not nxt and r.stats["overnight_positions"] == 0, f"next-session fills {nxt}")

    # 7. long-only blocks shorts
    r = _run(base_cfg(), market(), {0: tgt(-40)})
    add("short_blocked", not _fills(r) and r.stats["risk"]["short_blocked"] >= 1, str(r.stats["risk"]))

    # 8. per-symbol cap: 1000 shares requested -> 20% of 25k / 100 = 50 shares
    r = _run(base_cfg(), market(), {0: tgt(1000)})
    q = [x[3] for x in _fills(r) if x[3] > 0]
    add("position_cap", q == [50.0], f"buys {q}")

    # 9. gross cap: 200 + 200 shares @100 = 40k > 25k -> scaled to 125 each
    r = _run(base_cfg(max_position_frac=0.8), market(), {0: tgt(200, 200)})
    q = sorted(x[3] for x in _fills(r) if x[3] > 0)
    add("gross_cap", q == [125.0, 125.0], f"buys {q}")

    # 10. daily loss stop: -12% on a 5k position = -600 > 2% of 25k -> halt, flatten, ignore re-entry
    m = market(close_a={3: 88.0, **{t: 88.0 for t in range(4, 10)}}, open_a={t: 88.0 for t in range(4, 10)})
    r = _run(base_cfg(), m, {0: tgt(50), 4: tgt(50)})
    f = _fills(r)
    buys = [x for x in f if x[3] > 0 and x[1] < T_SESSION]
    sells = [x for x in f if x[3] < 0]
    add("daily_loss_halt", r.stats["halts"] == 1 and len(buys) == 1 and sells and sells[0][1] == 4, f"fills {f}")

    # 11. impact term: 0.1 x sigma(0.001) x sqrt(40/10000) on top of the half spread
    m = market(vol_a={1: 10_000.0}, sigma_a=0.001)
    r = _run(base_cfg(impact_coef=0.1), m, {0: tgt(40)})
    exp_px = 100.0 * (1 + 1e-4 + 0.1 * 0.001 * np.sqrt(40 / 10_000))
    got = _fills(r)[0][4]
    add("impact_model", abs(got - exp_px) < 1e-9, f"{got:.9f} vs {exp_px:.9f}")
    return out
