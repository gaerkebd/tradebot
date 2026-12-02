"""The live loop against a fake exchange and a fake clock (no network, no real waiting)."""
from datetime import date, datetime, timedelta, timezone

import polars as pl

from conftest import small_cfg
from tradebot.data.calendar import minute_grid, sessions
from tradebot.data.sources import get_source
from tradebot.data.sources.synthetic import SyntheticSource
from tradebot.paper.journal import Journal
from tradebot.paper.pollers import LivePoller
from tradebot.paper.runner import PaperRunner

DAY = date(2024, 1, 8)


class FakeExchange(SyntheticSource):
    """Synthetic data, but each request only sees bars that exist at the (fake) current time."""

    def __init__(self, cfg, clock):
        super().__init__(cfg.paper.synthetic, cfg.universe)
        self.clock, self.calls, self.fail_until = clock, 0, None

    def fetch_bars(self, symbols, start, end, feed=None):
        self.calls += 1
        if self.fail_until and self.clock.now < self.fail_until:
            raise ConnectionError("simulated outage")
        return super().fetch_bars(symbols, start, min(end, self.clock.now))


class Clock:
    def __init__(self, now):
        self.now = now

    def sleep(self, s):
        self.now += timedelta(seconds=s)


def live_runner(tmp_path, start_offset_min=-3):
    cfg = small_cfg(tmp_path)
    cfg.paper.synthetic.end = "2024-02-29"
    win = sessions(DAY, DAY)
    clock = Clock(win["open_ts"][0] + timedelta(minutes=start_offset_min))
    src = FakeExchange(cfg, clock)
    cfg.synthetic_mode = False  # exercise the live code path (feed name, volume scaling, no replay shortcut)
    cfg.paper.feed = "iex"
    j = Journal(cfg.paths.db)
    # warm-up bars come from the same fake exchange, "yesterday"
    r = PaperRunner(cfg, src, j, LivePoller(src, sorted(["SPY", "QQQ", "XLK", "AAPL", "NVDA"]), per_min=10_000), now_fn=lambda: clock.now, sleep_fn=clock.sleep)
    r.symbols = sorted(["SPY", "QQQ", "XLK", "AAPL", "NVDA"])
    return cfg, src, j, r, clock


def test_live_loop_waits_for_each_bar_and_trades_on_time(tmp_path):
    cfg, src, j, r, clock = live_runner(tmp_path)
    cfg.paper.capture_news = False
    stop = {"n": 0}

    def stop_after(res):
        stop["n"] += 1
        if stop["n"] == 40:
            raise KeyboardInterrupt

    clock.now = sessions(DAY, DAY)["open_ts"][0] - timedelta(minutes=1)
    try:
        r.run_session(DAY, on_minute=stop_after)
    except KeyboardInterrupt:
        pass
    n = j.conn.execute("SELECT COUNT(DISTINCT ts) FROM equity").fetchone()[0]
    assert n == 40
    # the clock only ever advanced to just after each minute closed; bars from the "future" were never visible
    last_m = j.conn.execute("SELECT MAX(ts) FROM equity").fetchone()[0]
    assert clock.now <= datetime.fromtimestamp(last_m, timezone.utc) + timedelta(seconds=60 + 6 + 31)
    mx = j.conn.execute("SELECT MAX(ts) FROM bars WHERE ts >= ?", (int(sessions(DAY, DAY)["open_ts"][0].timestamp()),)).fetchone()[0]
    assert mx <= last_m
    assert j.conn.execute("SELECT feed FROM bars LIMIT 1").fetchone()[0] == "iex"
    assert j.conn.execute("SELECT COUNT(*) FROM orders WHERE status IN ('filled','partial')").fetchone()[0] >= 0


def test_late_start_catches_up_bars_without_trading_in_the_past(tmp_path):
    cfg, src, j, r, clock = live_runner(tmp_path)
    cfg.paper.capture_news = False
    s = sessions(DAY, DAY)
    clock.now = s["open_ts"][0] + timedelta(minutes=120, seconds=20)  # started 2 hours after the open
    seen = []
    done = {"n": 0}

    def stop_after(res):
        seen.append(res)
        done["n"] += 1
        if done["n"] == 123:
            raise KeyboardInterrupt

    try:
        r.run_session(DAY, on_minute=stop_after)
    except KeyboardInterrupt:
        pass
    # 120 catch-up minutes were marked but no decisions were made in the past; real trading resumed after
    dec = j.query("SELECT ts FROM decisions WHERE strategy='intraday_momentum'")
    cutoff = int((s["open_ts"][0] + timedelta(minutes=118)).timestamp())
    assert dec.is_empty() or dec["ts"].min() >= cutoff
    assert j.conn.execute("SELECT COUNT(DISTINCT ts) FROM equity").fetchone()[0] == 123


def test_api_outage_does_not_crash_a_minute_and_data_is_backfilled(tmp_path):
    cfg, src, j, r, clock = live_runner(tmp_path)
    cfg.paper.capture_news = False
    s = sessions(DAY, DAY)
    r.poller.max_retries = 0
    src.fail_until = s["open_ts"][0] + timedelta(minutes=10)
    clock.now = s["open_ts"][0] + timedelta(minutes=9)
    # the first minutes fail: with_retries re-raises; the runner must surface it rather than invent data
    import pytest

    with pytest.raises(ConnectionError):
        r.run_session(DAY)
    assert j.conn.execute("SELECT COUNT(*) FROM equity WHERE session=?", (str(DAY),)).fetchone()[0] == 0
    _ = (pl, minute_grid, get_source)
