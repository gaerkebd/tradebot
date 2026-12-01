from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import polars as pl
import pytest

from tradebot.data.calendar import attach_session, minute_grid, sessions
from tradebot.data.corporate import forward_adjust
from tradebot.data.ingest import Manifest, RateLimiter, month_chunks, with_retries
from tradebot.data.schema import BAR_COLUMNS, conform
from tradebot.data.store import read_clean_bars, snapshot, verify_snapshot, write_parquet_atomic
from tradebot.data.validate import validate_symbol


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
    now = [0.0]
    slept = []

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


def test_month_chunks():
    ch = month_chunks(date(2024, 1, 15), date(2024, 3, 2))
    assert ch == [(date(2024, 1, 15), date(2024, 2, 1)), (date(2024, 2, 1), date(2024, 3, 1)), (date(2024, 3, 1), date(2024, 3, 2))]


def test_manifest_roundtrip(tmp_path):
    m = Manifest(tmp_path / "m.json")
    m.record("bars/A/2024-01", 10, "abc", complete=True)
    m.record("bars/A/2024-02", 5, "def", complete=False)
    m2 = Manifest(tmp_path / "m.json")
    assert m2.done("bars/A/2024-01") and not m2.done("bars/A/2024-02") and not m2.done("x")


def _bars(n=5, start="2024-11-27 14:30"):
    ts = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    return conform(pl.DataFrame({"symbol": ["A"] * n, "ts": ts, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}), BAR_COLUMNS)


def test_validator_catches_problems():
    s = sessions("2024-11-27", "2024-11-27")
    grid = minute_grid(s)
    good = attach_session(_bars(390), s)
    rep = validate_symbol(good, grid, "A", 0.99, 0.1)
    assert rep.hard_ok and rep.coverage == 1.0 and rep.coverage_ok
    dup = pl.concat([good, good.head(1)]).sort("ts")
    assert validate_symbol(dup, grid, "A", 0.99, 0.1).duplicate_keys == 1
    bad = good.with_columns(pl.when(pl.col("minute_of_session") == 3).then(20.0).otherwise(pl.col("low")).alias("low"))
    assert validate_symbol(bad, grid, "A", 0.99, 0.1).ohlc_violations == 1
    short = good.filter(pl.col("minute_of_session") < 300)
    r = validate_symbol(short, grid, "A", 0.99, 0.1)
    assert not r.coverage_ok and r.gap_days[0]["missing"] == 90
    jump = good.with_columns(pl.when(pl.col("minute_of_session") == 10).then(20.0).otherwise(pl.col("close")).alias("close"),
                             pl.when(pl.col("minute_of_session") == 10).then(21.0).otherwise(pl.col("high")).alias("high"))
    assert len(validate_symbol(jump, grid, "A", 0.99, 0.1).jumps_flagged) == 2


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


def test_store_snapshot_detects_change(tmp_path):
    root = tmp_path / "clean"
    write_parquet_atomic(_bars(3).with_columns(pl.lit(date(2024, 11, 27)).alias("session")), root / "bars" / "symbol=A" / "year=2024" / "data.parquet")
    from tradebot.data.store import write_snapshot

    write_snapshot(root, tmp_path / "snaps")
    assert verify_snapshot(root)[0]
    assert read_clean_bars(root, ["A"]).height == 3
    write_parquet_atomic(_bars(4).with_columns(pl.lit(date(2024, 11, 27)).alias("session")), root / "bars" / "symbol=A" / "year=2024" / "data.parquet")
    ok, _, probs = verify_snapshot(root)
    assert not ok and probs
    assert snapshot(root)["hash"]


def test_synthetic_pipeline_outputs(synth):
    import json
    from pathlib import Path

    v = json.loads((Path(synth.data.paths.clean) / "_validation.json").read_text())
    assert v["hard_errors"] == 0 and not v["coverage_failures"]
    assert verify_snapshot(synth.data.paths.clean)[0]
    nv = v["symbols"]["NVDA"]
    assert nv["jumps_flagged"] == []  # the split is explained, not flagged


def test_synthetic_is_deterministic(synth):
    from tradebot.data.sources.synthetic import SyntheticSource

    a = SyntheticSource(synth.data.synthetic, synth.universe)
    b = SyntheticSource(synth.data.synthetic, synth.universe)
    s, e = datetime(2024, 3, 1, tzinfo=timezone.utc), datetime(2024, 3, 5, tzinfo=timezone.utc)
    assert a.fetch_bars("AAPL", s, e).equals(b.fetch_bars("AAPL", s, e))
    assert np.isclose(a.fetch_daily("AAPL", s, e)["close"][-1], a.fetch_bars("AAPL", s, e)["close"][-1])


def test_partial_month_is_never_marked_complete(tmp_path):
    from tradebot.config import load_config
    from tradebot.data.ingest import ingest
    from tradebot.data.schema import BAR_COLUMNS, DIVIDEND_COLUMNS, NEWS_COLUMNS, SPLIT_COLUMNS, empty

    class Fake:
        name, calls_per_chunk = "fake", 0
        fetch_bars = staticmethod(lambda *a: empty(BAR_COLUMNS))
        fetch_daily = staticmethod(lambda *a: empty(BAR_COLUMNS))
        fetch_news = staticmethod(lambda *a: empty(NEWS_COLUMNS))
        fetch_splits = staticmethod(lambda *a: empty(SPLIT_COLUMNS))
        fetch_dividends = staticmethod(lambda *a: empty(DIVIDEND_COLUMNS))

    cfg = load_config(base=tmp_path)
    ingest(cfg, Fake(), ["AAPL"], date(2023, 12, 1), date(2024, 1, 16), news=False, progress=False)
    m = Manifest(tmp_path / "data/raw/_manifest.json")
    assert m.done("bars/AAPL/2023-12")          # full month, in the past
    assert not m.done("bars/AAPL/2024-01")      # range ended mid-month: must be re-fetched next run
