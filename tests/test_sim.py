import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tradebot.checks.golden import base_cfg, market, scenarios
from tradebot.sim.costs import CostModel
from tradebot.sim.engine import Simulator, arrays_from_frame
from tradebot.sim.portfolio import AccountingError, Portfolio
from tradebot.sim.strategies import HoldingSignal, NeverTrade, Scripted, SessionHold, random_entries


@pytest.mark.parametrize("name,ok,detail", scenarios(), ids=[s[0] for s in scenarios()])
def test_golden(name, ok, detail):
    assert ok, detail


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    targets=st.dictionaries(st.integers(0, 19), st.tuples(st.floats(-300, 300), st.floats(-300, 300)), max_size=10),
    moves=st.lists(st.floats(-0.03, 0.03), min_size=20, max_size=20),
    vols=st.lists(st.sampled_from([0.0, 30.0, 1000.0, 1e6]), min_size=20, max_size=20),
    allow_short=st.booleans(),
    fractional=st.booleans(),
)
def test_accounting_identity_holds(targets, moves, vols, allow_short, fractional):
    px = 100 * np.exp(np.cumsum(moves))
    m = market(open_a={t: float(px[t] * 0.999) for t in range(20)}, close_a={t: float(px[t]) for t in range(20)},
               vol_a={t: v for t, v in enumerate(vols)}, sigma_a=0.002)
    cfg = base_cfg(allow_short=allow_short, fractional_shares=fractional, impact_coef=0.2, max_position_frac=1.0)
    r = Simulator(cfg, m).run(Scripted({t: np.array(v) for t, v in targets.items()}))
    assert r.stats["overnight_positions"] == 0
    f = r.fills
    assert f.filter(~pl.col("forced") & (pl.col("t_fill") != pl.col("t_decision") + 1)).height == 0
    cash = float((-(f["qty"] * f["price"]) - f["fee"]).sum()) if f.height else 0.0
    assert r.equity[-1] == pytest.approx(cfg.initial_cash + cash, abs=1e-6)


def test_portfolio_detects_corruption():
    p = Portfolio(2, 1000.0)
    p.apply_fill(0, 5, 10.0, 0.1, 0.0)
    p.check(np.array([11.0, 1.0]))
    p.cash += 1.0
    with pytest.raises(AccountingError):
        p.check(np.array([11.0, 1.0]))


def test_portfolio_flip_and_partial():
    p = Portfolio(1, 1000.0)
    p.apply_fill(0, 10, 10.0, 0.0, 0.0)
    p.apply_fill(0, -4, 12.0, 0.0, 0.0)
    assert p.realized == pytest.approx(8.0)
    p.apply_fill(0, -10, 11.0, 0.0, 0.0)  # flip to -4 short
    assert p.pos[0] == -4 and p.realized == pytest.approx(8.0 + 6.0)
    p.check(np.array([9.0]))


def test_costs_sell_fees_and_buy_free():
    from tradebot.config import Costs

    cm = CostModel(Costs(), np.array([False]))
    f = cm.fees(np.array([100.0, -100.0, -1e9]), np.array([50.0, 50.0, 50.0]))
    assert f[0] == 0.0 and f[1] == pytest.approx(100 * 50 * 27.8e-6 + 100 * 0.000166)
    assert f[2] >= 8.30  # TAF capped, SEC fee not
    s = cm.slippage_per_share(np.array([0]), np.array([100.0]), np.array([10.0]), np.array([0.0]), np.array([np.nan]))
    assert s[0] == pytest.approx(0.01)


@pytest.fixture(scope="module")
def window(synth):
    from tradebot.features.build import load_features

    df = load_features(synth, columns=["symbol", "ts", "session", "minute_of_session", "session_minutes", "open", "high", "low", "close", "volume", "rv_60", "rv_15", "ret_15"])
    df = df.filter(pl.col("session") >= df["session"].max().replace(day=1))
    return arrays_from_frame(df, synth.universe.is_etf, ["ret_15"])


def test_never_trade_and_session_hold(synth, window):
    r = Simulator(synth.sim, window).run(NeverTrade())
    assert r.stats["net_pnl"] == 0.0 and r.fills.height == 0
    r2 = Simulator(synth.sim, window).run(SessionHold(window.symbols.index("SPY"), 0.2))
    assert r2.stats["overnight_positions"] == 0 and r2.fills.height > 0


def test_cost_monotonic(synth, window):
    from tradebot.config import SimCfg

    e = np.nan_to_num(window.extra["ret_15"]) > 0.001
    out = []
    for mult in (0.0, 1.0, 3.0):
        sc = SimCfg(**synth.sim.model_dump())
        sc.costs.slippage_multiplier = mult
        out.append(Simulator(sc, window).run(HoldingSignal(e, 15, 0.1)).stats["net_pnl"])
    assert out[0] >= out[1] >= out[2]


def test_view_history_and_random_entries(window):
    from tradebot.sim.engine import View

    v = View(5, window, np.zeros(window.N), 1.0)
    assert v.history("close", 3).shape == (3, window.N) and v.row("ret_15").shape == (window.N,)
    e = random_entries(10, 3, 0.5, 1, np.ones((10, 3), bool))
    assert e.dtype == bool and e.shape == (10, 3)


def test_gym_env(synth):
    from gymnasium.utils.env_checker import check_env

    from tradebot.features.build import load_features
    from tradebot.features.groups import default_registry
    from tradebot.sim.env import TradingEnv

    cols = default_registry().columns
    df = load_features(synth, ["SPY"]).sort("ts")
    df = df.filter(pl.col("session") >= df["session"].max().replace(day=1))
    m = arrays_from_frame(df, synth.universe.is_etf)
    env = TradingEnv(df.select(cols).to_numpy(), m, synth.sim)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    env.reset(seed=1, options={"session": 0})
    done, steps = False, 0
    while not done:
        _, _, done, _, info = env.step(1)
        steps += 1
    assert info["position"] == 0.0 and steps > 30


def test_streaming_pivot_matches_in_memory(synth):
    from tradebot.features.build import arrays_from_store, load_features

    cols = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "open", "high", "low", "close", "volume", "rv_60", "rv_15", "ret_15"]
    df = load_features(synth, columns=cols)
    a = arrays_from_frame(df, synth.universe.is_etf, ["ret_15"])
    b = arrays_from_store(synth, ["ret_15"])
    assert a.symbols == b.symbols and (a.ts == b.ts).all() and (a.session_id == b.session_id).all()
    for name in ("open", "close", "volume", "sigma"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)
    assert np.array_equal(a.extra["ret_15"], b.extra["ret_15"], equal_nan=True)
