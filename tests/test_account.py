from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tradebot.config import SimCfg
from tradebot.paper.account import PaperAccount, Tick
from tradebot.sim.costs import CostModel
from tradebot.sim.portfolio import AccountingError, Portfolio

T0 = datetime(2024, 3, 4, 14, 30, tzinfo=timezone.utc)
DAY = date(2024, 3, 4)


def cfg_(**kw):
    c = SimCfg()
    c.costs.half_spread_bps_etf = c.costs.half_spread_bps_stock = 0.0
    c.costs.impact_coef = 0.0
    c.risk.max_position_frac = 1.0
    c.risk.flatten_minutes_before_close = 0
    for k, v in kw.items():
        obj = c.costs if hasattr(c.costs, k) else c.risk if hasattr(c.risk, k) else c
        setattr(obj, k, v)
    return c


def tick(i, o=100.0, c=100.0, vol=1e6, n=10, session=DAY):
    return Tick(T0 + timedelta(minutes=i), session, np.array([o]), np.array([c]), np.array([vol]), np.array([0.001]), n - 1 - i, i == n - 1)


def acct(**kw):
    return PaperAccount("t", ["X"], np.array([True]), cfg_(**kw))


def test_order_fills_at_next_open_not_at_decision_price():
    a = acct()
    out0 = a.step(tick(0, 100, 100), lambda pos, eq: np.array([10.0]))
    assert out0.orders == [] and a.pf.pos[0] == 0
    out1 = a.step(tick(1, o=101, c=102), None)
    assert [o.status for o in out1.orders] == ["filled"] and out1.orders[0].fill_price == pytest.approx(101.0)
    assert a.pf.pos[0] == 10 and out1.orders[0].decision_ts == int(T0.timestamp()) and out1.orders[0].fill_ts == int(T0.timestamp()) + 60


def test_participation_cap_gives_partial_fill():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([100.0]))
    out = a.step(tick(1, vol=400.0), None)  # 5% of 400 = 20 shares
    assert out.orders[0].status == "partial" and a.pf.pos[0] == 20


def test_no_volume_means_unfilled():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([5.0]))
    out = a.step(tick(1, vol=0.0), None)
    assert out.orders[0].status == "unfilled" and a.pf.pos[0] == 0


def test_pending_order_expires_after_a_gap():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([5.0]))
    out = a.step(tick(3), None)  # minute 1 and 2 never processed (outage)
    assert out.orders == [] and a.pf.pos[0] == 0


def test_forced_close_at_last_bar_and_never_overnight():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([10.0]))
    a.step(tick(1), lambda pos, eq: np.array([10.0]))
    out = a.step(tick(2, c=105.0, n=3), lambda pos, eq: np.array([10.0]))
    assert a.pf.pos[0] == 0 and out.orders[-1].forced and out.orders[-1].status == "forced"
    assert out.equity == pytest.approx(25_000 + 10 * 5.0 - out.orders[-1].fee)


def test_flatten_window_and_daily_loss_halt():
    a = acct(flatten_minutes_before_close=3)
    a.flatten_minutes = 3
    a.step(tick(0, n=10), lambda pos, eq: np.array([10.0]))
    a.step(tick(1, n=10), lambda pos, eq: np.array([10.0]))
    assert a.pf.pos[0] == 10
    out = a.step(tick(6, n=10), lambda pos, eq: np.array([10.0]))  # mtc=3 not < 3: still allowed
    out = a.step(tick(7, n=10), lambda pos, eq: np.array([10.0]))  # mtc=2 < 3 -> target forced to zero
    assert out.target is not None and out.target[0] == 0
    b = acct()
    b.step(tick(0, c=100), lambda pos, eq: np.array([240.0]))
    b.step(tick(1, o=100, c=100), lambda pos, eq: np.array([240.0]))
    out = b.step(tick(2, o=100, c=90), lambda pos, eq: np.array([240.0]))  # -2400 on 25k -> beyond 2% limit
    assert out.halted and out.target is not None and out.target[0] == 0


def test_state_roundtrip_resumes_identically():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([7.0]))
    a.step(tick(1, o=100, c=103), lambda pos, eq: np.array([7.0]))
    st_ = a.to_state()
    b = acct()
    b.load_state(st_, DAY)
    for x in (a, b):
        x.step(tick(2, o=103, c=104), None)
    assert a.pf.cash == pytest.approx(b.pf.cash) and np.array_equal(a.pf.pos, b.pf.pos) and a.sod == b.sod


def test_leftover_position_from_a_crashed_session_is_closed_next_day():
    a = acct()
    a.step(tick(0), lambda pos, eq: np.array([5.0]))
    a.step(tick(1), None)
    assert a.pf.pos[0] == 5
    nxt = Tick(T0 + timedelta(days=1), date(2024, 3, 5), np.array([99.0]), np.array([99.0]), np.array([1e6]), np.array([0.001]), 9, False)
    out = a.step(nxt, None)
    assert a.pf.pos[0] == 0 and any(o.forced for o in out.orders)


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(targets=st.lists(st.floats(-300, 300), min_size=12, max_size=12), moves=st.lists(st.floats(-0.03, 0.03), min_size=12, max_size=12),
       vols=st.lists(st.sampled_from([0.0, 30.0, 1000.0, 1e6]), min_size=12, max_size=12), allow_short=st.booleans(), frac=st.booleans())
def test_accounting_identity_and_flat_at_close(targets, moves, vols, allow_short, frac):
    px = 100 * np.exp(np.cumsum(moves))
    c = cfg_(allow_short=allow_short, fractional_shares=frac, impact_coef=0.2)
    a = PaperAccount("t", ["X"], np.array([False]), c)
    cash_flow = 0.0
    for i in range(12):
        t = tick(i, o=float(px[i] * 0.999), c=float(px[i]), vol=vols[i], n=12)
        out = a.step(t, lambda pos, eq, i=i: np.array([targets[i]]))
        cash_flow += sum(-(o.qty_filled * o.fill_price) - o.fee for o in out.orders if o.qty_filled)
    assert a.pf.pos[0] == 0
    assert a.pf.cash == pytest.approx(25_000 + cash_flow, abs=1e-6)


def test_portfolio_detects_corruption_and_handles_flips():
    p = Portfolio(2, 1000.0)
    p.apply_fill(0, 5, 10.0, 0.1, 0.0)
    p.check(np.array([11.0, 1.0]))
    p.cash += 1.0
    with pytest.raises(AccountingError):
        p.check(np.array([11.0, 1.0]))
    q = Portfolio(1, 1000.0)
    q.apply_fill(0, 10, 10.0, 0.0, 0.0)
    q.apply_fill(0, -4, 12.0, 0.0, 0.0)
    assert q.realized == pytest.approx(8.0)
    q.apply_fill(0, -10, 11.0, 0.0, 0.0)  # flip to -4
    assert q.pos[0] == -4 and q.realized == pytest.approx(14.0)
    q.check(np.array([9.0]))


def test_costs_sell_fees_and_buy_free():
    from tradebot.config import Costs

    cm = CostModel(Costs(), np.array([False]))
    f = cm.fees(np.array([100.0, -100.0, -1e9]), np.array([50.0, 50.0, 50.0]))
    assert f[0] == 0.0 and f[1] == pytest.approx(100 * 50 * 27.8e-6 + 100 * 0.000166)
    assert f[2] >= 8.30
    s = cm.slippage_per_share(np.array([0]), np.array([100.0]), np.array([10.0]), np.array([0.0]), np.array([np.nan]))
    assert s[0] == pytest.approx(0.01)


def test_risk_clip():
    from tradebot.risk.limits import RiskManager

    r = RiskManager(SimCfg().risk, allow_short=False, fractional=False)
    t = r.clip(np.array([-5.0, 1e6, 10.0]), np.array([100.0, 100.0, 100.0]), 25_000.0)
    assert t[0] == 0 and t[1] == 50 and t[2] == 10  # shorts blocked, 20% cap = $5k = 50 shares
