from datetime import datetime, timezone

import numpy as np
import pytest

from tradebot.config import StrategyCfg, load_config
from tradebot.paper.strategies import Ctx, EodMomentum, IntradayMomentum, NeverTrade, SessionHold, build_strategy

SYMS = ["SPY", "QQQ", "AAPL"]


def ctx(t=0, mtc=100, **feats):
    f = {"ret_since_close": np.zeros(3), "ret_15": np.zeros(3)}
    f.update({k: np.array(v, dtype=float) for k, v in feats.items()})
    return Ctx(datetime(2024, 3, 4, 15, tzinfo=timezone.utc), SYMS, f, np.array([500.0, 400.0, 100.0]), np.zeros(3), 25_000.0, mtc, t)


def test_eod_momentum_only_decides_at_its_minute_and_is_long_only():
    s = EodMomentum("e", symbols=["SPY", "QQQ"], decide_minutes_to_close=30, position_frac=0.2, entry_edge_bps=1.0)
    assert s.on_bar(ctx(mtc=31, ret_since_close=[0.01, 0.01, 0.01])) is None
    tgt = s.on_bar(ctx(mtc=30, ret_since_close=[0.01, -0.01, 0.01]))
    assert tgt[0] == pytest.approx(0.2 * 25_000 / 500) and tgt[1] == 0 and tgt[2] == 0  # QQQ negative -> flat; AAPL not in universe
    sh = EodMomentum("e", decide_minutes_to_close=30, allow_short=True)
    assert sh.on_bar(ctx(mtc=30, ret_since_close=[0, -0.01, 0]))[1] < 0
    assert s.flatten_minutes == 0  # hold to the close


def test_intraday_momentum_holds_then_exits():
    s = IntradayMomentum("m", threshold=0.002, hold_minutes=3, size_frac=0.1)
    t0 = s.on_bar(ctx(t=0, ret_15=[0.01, 0, 0]))
    assert t0[0] == pytest.approx(0.1 * 25_000 / 500) and t0[1] == 0
    assert s.on_bar(ctx(t=2, ret_15=[0, 0, 0]))[0] == t0[0]  # still held
    assert s.on_bar(ctx(t=3, ret_15=[0, 0, 0]))[0] == 0  # expired
    st = s.get_state()
    s2 = IntradayMomentum("m")
    s2.set_state(st)
    assert s2.expiry == s.expiry


def test_benchmarks_and_factory():
    assert not NeverTrade("n").on_bar(ctx()).any()
    h = SessionHold("h", "SPY", 0.2).on_bar(ctx())
    assert h[0] == pytest.approx(0.2 * 25_000 / 500) and h[1:].sum() == 0
    cfg = load_config(synthetic=True)
    assert isinstance(build_strategy(StrategyCfg(name="x", kind="never_trade"), cfg), NeverTrade)
    with pytest.raises(ValueError):
        build_strategy(StrategyCfg(name="x", kind="nope"), cfg)
