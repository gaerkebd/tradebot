import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from tradebot.config import SplitCfg
from tradebot.train.metrics import deflated_sharpe, round_trips
from tradebot.train.splits import add_months, make_folds


def _sessions(a, b):
    from tradebot.data.calendar import sessions

    return sessions(a, b)["session"].to_list()


def test_folds_are_ordered_embargoed_and_before_vault():
    ss = _sessions("2019-01-01", "2025-12-31")
    folds, vault = make_folds(ss, SplitCfg())
    assert vault == date(2025, 1, 1)
    assert len(folds) > 10
    for f in folds:
        assert f.train[1] < f.val[0] or f.train[1] <= f.val[0]
        tr_sessions = [s for s in ss if f.train[0] <= s < f.train[1]]
        va_sessions = [s for s in ss if f.val[0] <= s < f.val[1]]
        assert tr_sessions[-1] < va_sessions[0]
        gap = [s for s in ss if tr_sessions[-1] < s < va_sessions[0]]
        assert len(gap) >= 1  # embargo
        assert f.test[1] <= vault
    assert add_months(date(2024, 11, 1), 3) == date(2025, 2, 1)


def test_round_trips_and_pnl():
    f = pl.DataFrame({"t_decision": [0, 1, 2, 3], "t_fill": [1, 2, 3, 4], "i": [0, 0, 0, 0], "qty": [10.0, -10.0, 5.0, -5.0],
                      "price": [10.0, 11.0, 10.0, 9.0], "slip": [0.0] * 4, "fee": [0.0, 0.1, 0.0, 0.1], "forced": [False] * 4})
    t = round_trips(f)
    assert t["pnl"].to_list() == pytest.approx([9.9, -5.1])


def test_deflated_sharpe_penalizes_trials():
    a = deflated_sharpe(0.1, 250, 1, None)
    b = deflated_sharpe(0.1, 250, 100, 0.002)
    assert 0 < b < a < 1
    assert math.isnan(deflated_sharpe(0.1, 2, 1, None))


def test_walk_forward_runs_and_is_deterministic(synth):
    from tradebot.train.loop import walk_forward

    a = walk_forward(synth, max_folds=1, record_trial=False, track=False)
    b = walk_forward(synth, max_folds=1, record_trial=False, track=False, baselines=True)
    assert a["metrics_hash"] == b["metrics_hash"]
    assert a["folds"] == 1 and "baselines" in a and a["baselines"]["never_trade"]["net_pnl"] == 0.0
    assert a["provenance"]["snapshot"] != "none"


def test_shuffled_labels_learn_nothing(synth):
    from tradebot.train.loop import walk_forward

    s = walk_forward(synth, shuffle_labels=True, baselines=False, max_folds=1, record_trial=False, track=False)
    assert math.isnan(s["auc_mean"]) or abs(s["auc_mean"] - 0.5) < 0.03
    assert s["net_pnl"] <= 0.0


def test_ledger_and_tracking(synth, tmp_path):
    from tradebot.config import TrackingCfg
    from tradebot.train.loop import _ledger, walk_forward

    synth.train.tracking = TrackingCfg(mlflow_uri=str(tmp_path / "runs/mlruns"), trials_ledger=str(tmp_path / "runs/trials.jsonl"))
    walk_forward(synth, max_folds=1, baselines=False, note="t1")
    s = walk_forward(synth, max_folds=1, baselines=False, note="t2")
    assert len(_ledger(synth)) == 2 and s["n_trials"] == 2
    assert list((tmp_path / "runs").glob("walkforward_*.json"))


def test_policy_long_only_and_short(synth):
    from tradebot.config import SimCfg
    from tradebot.train.loop import policy, sizing

    class M:
        sigma = np.array([[0.001, np.nan]])

    pred = np.array([[5e-4, -5e-4]])
    e, d, s = policy(synth, M, pred, 0.001)
    assert e.tolist() == [[True, False]] and s[0, 1] == 0.0
    cfg2 = synth.model_copy(deep=True)
    cfg2.sim = SimCfg(**{**synth.sim.model_dump(), "allow_short": True})
    e2, d2, _ = policy(cfg2, M, pred, 0.001)
    assert e2.tolist() == [[True, True]] and d2.tolist() == [[1.0, -1.0]]
    assert sizing(synth, np.array([[0.0005]]), 0.001)[0, 0] == pytest.approx(0.2)
