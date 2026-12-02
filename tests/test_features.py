from datetime import date

import numpy as np
import polars as pl
import pytest

from tradebot.data.calendar import sessions
from tradebot.features.compute import build_panels, compute_features, market_context
from tradebot.features.groups import default_registry
from tradebot.features.labels import add_labels
from tradebot.features.registry import FeatureGroup, Inputs, LeakageError, Registry, probe


@pytest.fixture(scope="module")
def inputs(replayed):
    cfg, j, *_ = replayed
    win = sessions("2023-12-20", "2024-01-22").tail(14)
    bars = j.read_bars("synthetic", win["open_ts"][0], win["close_ts"][-1], sorted(cfg.symbols))
    panels = build_panels(bars, win, j.read_splits())
    ctx = market_context(panels, cfg.universe)
    return {s: Inputs(panel=panels[s], market=ctx, sessions=win, sector=cfg.universe.sector_of(s)) for s in ["AAPL", "SPY"]}


@pytest.mark.parametrize("sym", ["AAPL", "SPY"])
def test_truncation_and_shuffle_probes_pass(inputs, sym):
    reg = default_registry()
    assert probe(reg, inputs[sym], cuts=10, seed=5) == []
    assert probe(reg, inputs[sym], cuts=6, seed=6, shuffle_future=True) == []


def test_canary_is_refused(inputs):
    reg = default_registry()
    with pytest.raises(LeakageError):
        reg.add(FeatureGroup("cheat", ["cheat"], "none", lambda d, i: d.with_columns(pl.col("adj_close").shift(-1).alias("cheat"))), probe_inputs=inputs["AAPL"])
    with pytest.raises(ValueError):
        reg.add(reg.groups[0])


def test_live_features_equal_batch_features(replayed):
    """What a strategy sees live at minute m (data only up to m) equals the batch dataset row for m."""
    cfg, j, *_ = replayed
    day = date(2024, 1, 17)
    win = sessions("2023-12-20", day).tail(cfg.paper.warmup_sessions + 1)
    bars = j.read_bars("synthetic", win["open_ts"][0], win["close_ts"][-1], sorted(cfg.symbols))
    sp = j.read_splits()
    batch = compute_features(bars, win, sp, cfg.universe).filter(pl.col("session") == day)
    cols = default_registry().columns
    for k in (5, 100, 250, 358, 389):
        m = batch["ts"].unique().sort()[k]
        live = compute_features(bars.filter(pl.col("ts") <= m), win, sp, cfg.universe, upto=m).filter(pl.col("ts") == m).sort("symbol")
        ref = batch.filter(pl.col("ts") == m).sort("symbol")
        assert live.height == ref.height == len(cfg.symbols)
        for c in cols:
            a, b = live[c].to_numpy().astype(float), ref[c].to_numpy().astype(float)
            assert np.allclose(a, b, equal_nan=True, rtol=1e-5, atol=1e-7), (c, k)


def test_labels_use_next_open_and_stay_in_session():
    n = 6
    df = pl.DataFrame({"ts": list(range(n)), "session": [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 3,
                       "adj_open": [10.0, 11, 12, 20, 21, 22], "adj_close": [10.5, 11.5, 12.5, 20.5, 21.5, 22.5],
                       "adj_high": [10.6, 11.6, 12.6, 20.6, 21.6, 22.6], "adj_low": [9.9, 10.9, 11.9, 19.9, 20.9, 21.9], "rv_60": [0.01] * n})
    df = df.with_columns(pl.from_epoch(pl.col("ts") * 60).dt.replace_time_zone("UTC").dt.cast_time_unit("us").alias("ts"))
    out = add_labels(df, horizon=2, cost_bps=0.0, barrier_k=1.0)
    assert out["fwd_ret"][0] == pytest.approx(np.log(12.5 / 11.0))
    assert out["fwd_ret"][1] is None and out["fwd_ret"][2] is None  # would cross the session close
    assert out["fwd_ret"][3] == pytest.approx(np.log(22.5 / 21.0))
    assert add_labels(df, horizon=2, cost_bps=5.0, barrier_k=1.0)["y_net"][0] == pytest.approx(np.log(12.5 / 11.0) - 5e-4)


def test_triple_barrier_direction():
    n = 4
    base = pl.DataFrame({"ts": list(range(n)), "session": [date(2024, 1, 2)] * n, "adj_open": [100.0] * n, "adj_close": [100.0] * n, "rv_60": [0.01] * n})
    base = base.with_columns(pl.from_epoch(pl.col("ts") * 60).dt.replace_time_zone("UTC").dt.cast_time_unit("us").alias("ts"))
    flat = [100.0] * n
    up = base.with_columns(pl.Series("adj_high", [100.0, 102.0, 100.0, 100.0]), pl.Series("adj_low", flat))
    dn = base.with_columns(pl.Series("adj_high", flat), pl.Series("adj_low", [100.0, 98.0, 100.0, 100.0]))
    both = base.with_columns(pl.Series("adj_high", [100.0, 102.0, 100.0, 100.0]), pl.Series("adj_low", [100.0, 98.0, 100.0, 100.0]))
    nothing = base.with_columns(pl.Series("adj_high", flat), pl.Series("adj_low", flat))
    k = dict(horizon=2, cost_bps=0.0, barrier_k=1.0)
    assert add_labels(up, **k)["y_tb"][0] == 1.0
    assert add_labels(dn, **k)["y_tb"][0] == -1.0
    assert add_labels(both, **k)["y_tb"][0] == -1.0  # conservative
    assert add_labels(nothing, **k)["y_tb"][0] == 0.0
