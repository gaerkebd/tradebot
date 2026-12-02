from datetime import date, datetime, timezone

import pandas as pd
import polars as pl
import pytest

from tradebot.data.calendar import attach_session, minute_grid, sessions
from tradebot.data.corporate import forward_adjust
from tradebot.data.net import RateLimiter, with_retries
from tradebot.data.sources.alpaca import AlpacaSource, bars_frame_from_alpaca
from tradebot.data.sources.synthetic import SyntheticSource
from tradebot.config import load_config


def test_calendar_half_day_and_grid():
    s = sessions("2024-11-27", "2024-11-29")
    assert s["minutes"].to_list() == [390, 210]
    assert s["half_day"].to_list() == [False, True]
    g = minute_grid(s)
    assert g.height == 600
    assert g["minute_of_session"].max() == 389


def test_attach_session_drops_extended_hours():
    s = sessions("2024-11-27", "2024-11-27")
    ts = [datetime(2024, 11, 27, 13, 0, tzinfo=timezone.utc), datetime(2024, 11, 27, 14, 30, tzinfo=timezone.utc),
          datetime(2024, 11, 27, 21, 0, tzinfo=timezone.utc)]
    df = pl.DataFrame({"ts": ts}).with_columns(pl.col("ts").dt.cast_time_unit("us"))
    out = attach_session(df, s)
    assert out.height == 1 and out["minute_of_session"][0] == 0


def test_rate_limiter_waits():
    now, slept = [0.0], []

    def sleep(x):
        slept.append(x)
        now[0] += x

    rl = RateLimiter(3, clock=lambda: now[0], sleep=sleep)
    for _ in range(4):
        rl.acquire()
    assert slept and slept[0] == pytest.approx(60.01)


def test_retries_then_success_and_failure():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("x")
        return 7

    assert with_retries(flaky, 5, sleep=lambda s: None, base=0.0) == 7
    with pytest.raises(ConnectionError):
        with_retries(lambda: (_ for _ in ()).throw(ConnectionError("y")), 2, sleep=lambda s: None, base=0.0)
    with pytest.raises(ValueError):
        with_retries(lambda: (_ for _ in ()).throw(ValueError("bug")), 5, sleep=lambda s: None)


def test_forward_adjust_is_continuous_and_point_in_time():
    df = pl.DataFrame({"symbol": ["A"] * 4, "ts": pd.date_range("2024-06-06", periods=4, freq="1D", tz="UTC"),
                       "session": [date(2024, 6, 6), date(2024, 6, 7), date(2024, 6, 10), date(2024, 6, 11)],
                       "open": [100.0, 100, 10, 10], "high": [100.0, 100, 10, 10], "low": [100.0, 100, 10, 10],
                       "close": [100.0, 100, 10, 10], "vwap": [100.0, 100, 10, 10], "volume": [1.0, 1, 10, 10]})
    sp = pl.DataFrame({"symbol": ["A"], "ex_date": [date(2024, 6, 10)], "ratio": [10.0]})
    out = forward_adjust(df, sp)
    assert out["adj_close"].to_list() == [100.0, 100.0, 100.0, 100.0]
    assert out["adj_close"][:2].to_list() == df["close"][:2].to_list()  # past untouched
    assert out["adj_volume"].to_list() == [1.0, 1.0, 1.0, 1.0]
    assert forward_adjust(df, sp.clear())["adj_close"].to_list() == df["close"].to_list()


def test_synthetic_is_deterministic_and_multi_symbol():
    cfg = load_config(synthetic=True)
    cfg.paper.synthetic.start, cfg.paper.synthetic.end = "2024-02-01", "2024-02-29"
    a, b = SyntheticSource(cfg.paper.synthetic, cfg.universe), SyntheticSource(cfg.paper.synthetic, cfg.universe)
    s, e = datetime(2024, 2, 5, tzinfo=timezone.utc), datetime(2024, 2, 7, tzinfo=timezone.utc)
    x = a.fetch_bars(["AAPL", "SPY"], s, e)
    assert x.equals(b.fetch_bars(["AAPL", "SPY"], s, e))
    assert set(x["symbol"]) == {"AAPL", "SPY"}


def test_bars_frame_from_alpaca_multi_symbol():
    idx = pd.MultiIndex.from_tuples([("AAPL", pd.Timestamp("2024-01-02 14:30", tz="UTC")), ("SPY", pd.Timestamp("2024-01-02 14:30", tz="UTC"))],
                                    names=["symbol", "timestamp"])
    pdf = pd.DataFrame({"open": [1.0, 2], "high": [1.0, 2], "low": [1.0, 2], "close": [1.0, 2], "volume": [10.0, 20], "trade_count": [1.0, 2], "vwap": [1.0, 2]}, index=idx)
    df = bars_frame_from_alpaca(pdf, None)
    assert df["symbol"].to_list() == ["AAPL", "SPY"]
    assert str(df["ts"].dtype) == "Datetime(time_unit='us', time_zone='UTC')"
    assert bars_frame_from_alpaca(None, None).height == 0


def test_alpaca_news_and_splits_parsing_with_fake_clients():
    from types import SimpleNamespace

    src = AlpacaSource.__new__(AlpacaSource)
    src.feed = "iex"
    split = SimpleNamespace(model_dump=lambda: {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1})
    src.corp = SimpleNamespace(get_corporate_actions=lambda req: SimpleNamespace(data={"forward_splits": [split], "reverse_splits": []}))
    news = [{"id": 1, "headline": "h", "summary": "s", "source": "x", "created_at": datetime(2024, 1, 2, 15, tzinfo=timezone.utc), "symbols": ["AAPL", "MSFT", "ZZZ"]}]
    src.news = SimpleNamespace(get_news=lambda req: SimpleNamespace(data={"news": news}))
    s, e = datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 12, 31, tzinfo=timezone.utc)
    assert src.fetch_splits(["NVDA"], s, e)["ratio"].to_list() == [10.0]
    n = src.fetch_news(["AAPL", "MSFT"], s, e)
    assert sorted(n["symbol"].to_list()) == ["AAPL", "MSFT"]  # unrequested symbols dropped


def test_alpaca_from_env_requires_keys(monkeypatch, tmp_path):
    import tradebot.data.sources.alpaca as alpaca_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(alpaca_mod, "_load_dotenv", lambda *a, **k: None)  # never read the real .env in tests
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        AlpacaSource.from_env()


def test_no_trading_client_anywhere_in_source():
    """Safety: nothing in this repo may import a broker/trading client or call an order endpoint."""
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    bad = re.compile(r"alpaca\.trading|TradingClient|submit_order|MarketOrderRequest|paper-api\.alpaca|api\.alpaca\.markets/v2/orders")
    hits = [str(p) for p in root.rglob("*.py") if bad.search(p.read_text())]
    assert hits == []
