from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tradebot.data.schema import SPLIT_COLUMNS
from tradebot.data.store import read_optional
from tradebot.features.build import _probe_slice, build_inputs, labeled_news, load_features, market_context, session_range, verify_features
from tradebot.features.groups import default_registry
from tradebot.features.labels import add_labels
from tradebot.features.registry import FeatureGroup, LeakageError, Registry, probe


@pytest.fixture(scope="module")
def probe_inputs(synth):
    clean = synth.data.paths.clean
    sess = session_range(clean)
    sp = read_optional(Path(clean) / "splits.parquet", SPLIT_COLUMNS)
    ctx = market_context(clean, synth, sess, sp)
    news = labeled_news(clean)
    return {s: _probe_slice(build_inputs(synth, s, sess, sp, ctx, news), 22) for s in ["AAPL", "NVDA", "SPY"]}


@pytest.mark.parametrize("sym", ["AAPL", "NVDA", "SPY"])
def test_truncation_and_shuffle_probes_pass(probe_inputs, sym):
    reg = default_registry()
    assert probe(reg, probe_inputs[sym], cuts=12, seed=5) == []
    assert probe(reg, probe_inputs[sym], cuts=8, seed=6, shuffle_future=True) == []


def test_canary_is_refused(probe_inputs):
    reg = default_registry()
    with pytest.raises(LeakageError):
        reg.add(FeatureGroup("cheat", ["cheat"], "none", lambda d, i: d.with_columns(pl.col("adj_close").shift(-1).alias("cheat"))), probe_inputs=probe_inputs["AAPL"])
    with pytest.raises(ValueError):
        reg.add(reg.groups[0])


def test_registry_reports_missing_columns(probe_inputs):
    r = Registry([FeatureGroup("broken", ["nope"], "none", lambda d, i: d)])
    with pytest.raises(ValueError):
        r.compute(probe_inputs["AAPL"])


def test_feature_store_shape_and_integrity(synth):
    ok, probs = verify_features(synth)
    assert ok, probs
    df = load_features(synth)
    cols = default_registry().columns
    assert set(cols) <= set(df.columns)
    assert df.select(pl.col("symbol").n_unique()).item() == 5
    # news features exist and carry the planted information for stocks
    st = df.filter(pl.col("symbol").is_in(["AAPL", "NVDA"]))
    assert st["news_count_60"].sum() > 0
    assert st.select(pl.corr("news_sent_60", "fwd_ret")).item() > 0.02


def test_labels_use_next_open_and_stay_in_session():
    n = 6
    df = pl.DataFrame({"ts": list(range(n)), "session": [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 3,
                       "adj_open": [10.0, 11, 12, 20, 21, 22], "adj_close": [10.5, 11.5, 12.5, 20.5, 21.5, 22.5],
                       "adj_high": [10.6, 11.6, 12.6, 20.6, 21.6, 22.6], "adj_low": [9.9, 10.9, 11.9, 19.9, 20.9, 21.9],
                       "rv_60": [0.01] * n})
    df = df.with_columns(pl.from_epoch(pl.col("ts") * 60).dt.replace_time_zone("UTC").dt.cast_time_unit("us").alias("ts"))
    out = add_labels(df, horizon=2, cost_bps=0.0, barrier_k=1.0)
    assert out["fwd_ret"][0] == pytest.approx(np.log(12.5 / 11.0))
    assert out["fwd_ret"][1] is None and out["fwd_ret"][2] is None  # would cross the session close
    assert out["fwd_ret"][3] == pytest.approx(np.log(22.5 / 21.0))
    out2 = add_labels(df, horizon=2, cost_bps=5.0, barrier_k=1.0)
    assert out2["y_net"][0] == pytest.approx(np.log(12.5 / 11.0) - 5e-4)


def test_triple_barrier_direction():
    n = 4
    base = pl.DataFrame({"ts": list(range(n)), "session": [date(2024, 1, 2)] * n, "adj_open": [100.0] * n, "adj_close": [100.0] * n, "rv_60": [0.01] * n})
    base = base.with_columns(pl.from_epoch(pl.col("ts") * 60).dt.replace_time_zone("UTC").dt.cast_time_unit("us").alias("ts"))
    up = base.with_columns(pl.Series("adj_high", [100.0, 102.0, 100.0, 100.0]), pl.Series("adj_low", [100.0] * n))
    dn = base.with_columns(pl.Series("adj_high", [100.0] * n), pl.Series("adj_low", [100.0, 98.0, 100.0, 100.0]))
    both = base.with_columns(pl.Series("adj_high", [100.0, 102.0, 100.0, 100.0]), pl.Series("adj_low", [100.0, 98.0, 100.0, 100.0]))
    flat = base.with_columns(pl.Series("adj_high", [100.0] * n), pl.Series("adj_low", [100.0] * n))
    k = dict(horizon=2, cost_bps=0.0, barrier_k=1.0)
    assert add_labels(up, **k)["y_tb"][0] == 1.0
    assert add_labels(dn, **k)["y_tb"][0] == -1.0
    assert add_labels(both, **k)["y_tb"][0] == -1.0  # conservative
    assert add_labels(flat, **k)["y_tb"][0] == 0.0
