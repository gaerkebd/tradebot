import numpy as np
import polars as pl

from tradebot.niches.eod import EOD_FEATURES, decay_table, eod_dataset, eod_rows, execution_audit, policies, run_eod, simulate, truncation_probe


def test_eod_features_are_point_in_time(synth):
    assert truncation_probe(synth, n_cuts=15, symbols=["SPY", "QQQ"]) == []


def test_eod_label_is_1530_open_to_close(synth):
    from tradebot.features.build import load_features

    mins = load_features(synth, ["SPY"], columns=["symbol", "ts", "session", "minute_of_session", "session_minutes", "open", "close", "volume", "gap"])
    rows = eod_rows(mins, 31)
    sess = rows["session"][40]
    d = mins.filter(pl.col("session") == sess).sort("ts")
    n = d["session_minutes"][0]
    exp = np.log(d["close"][n - 1] / d["open"][n - 30])
    assert rows.filter(pl.col("session") == sess)["y"][0] == np.float64(exp) or abs(rows.filter(pl.col("session") == sess)["y"][0] - exp) < 1e-12
    r = rows.filter(pl.col("session") == sess)
    assert abs(r["r_day"][0] - (float(d["gap"][0]) + np.log(d["close"][n - 31] / d["open"][0]))) < 1e-6


def test_eod_execution_schedule(synth):
    from tradebot.features.build import arrays_from_store

    rows = eod_dataset(synth)
    start = rows["session"].unique().sort()[-40]
    rows = rows.filter(pl.col("session") >= start)
    m = arrays_from_store(synth, [], start=start, symbols=sorted(rows["symbol"].unique().to_list()))
    for name in ("rule_long_short", "always_long"):
        d, short = policies(rows, None, 1.0, 0, 0)[name]
        a = execution_audit(synth, m, simulate(synth, m, rows, d, short))
        assert a["ok"] and a["entries"] == a["exits"] and a["entries"] >= 0.95 * int((d != 0).sum()), a


def test_eod_walk_forward_and_decay(synth):
    s = run_eod(synth, max_folds=1, track=False)
    assert s["folds"] == 1 and {"rule_long_short", "model_long_short", "random", "never_trade"} <= set(s["policies"])
    assert s["policies"]["never_trade"]["net_pnl"] == 0.0
    dt = decay_table(eod_dataset(synth), 1.5)
    assert {"year", "net_bps_per_trade", "corr_rday_last30"} <= set(dt.columns)
    assert set(EOD_FEATURES) <= set(eod_dataset(synth).columns)
