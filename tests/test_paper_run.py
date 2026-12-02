import json
from datetime import date, datetime, timezone

import numpy as np
import polars as pl
import pytest

from tradebot.paper.finalize import derive_trades
from tradebot.pipeline.dataset import usable_sessions


def test_every_session_finalized_and_exported(replayed):
    cfg, j, _, todo, _ = replayed
    assert j.sessions_with_status("finalized") == todo
    for name in ("bars", "orders", "decisions", "equity", "trades"):
        assert len(list((cfg.paths.parquet / name).glob("session=*.parquet"))) >= 10
    man = json.loads((cfg.paths.dataset / "_manifest.json").read_text())
    assert sorted(man) == [str(s) for s in todo]
    assert len(usable_sessions(cfg)) == len(todo)


def test_equity_is_continuous_and_nothing_is_held_overnight(replayed):
    cfg, j, *_ = replayed
    eq = j.query("SELECT strategy, session, ts, equity, n_pos FROM equity ORDER BY strategy, ts")
    # one row per minute per strategy per session
    counts = eq.group_by("strategy", "session").len()
    assert counts["len"].unique().to_list() == [390]
    # the last bar of every session is flat
    last = eq.group_by("strategy", "session").agg(pl.col("n_pos").last())
    assert last["n_pos"].sum() == 0
    # cash never trades: its equity is constant
    assert eq.filter(pl.col("strategy") == "cash")["equity"].unique().to_list() == [cfg.sim.initial_cash]
    # day-over-day, start equity equals prior end equity (no phantom money)
    d = eq.group_by("strategy", "session", maintain_order=True).agg(pl.col("equity").first().alias("a"), pl.col("equity").last().alias("b"))
    for (s,), g in d.group_by("strategy", maintain_order=True):
        gap = (g["a"][1:] - g["b"][:-1]).abs().max()
        assert gap < 0.01 * cfg.sim.initial_cash * 0.02  # open-bar mark only moves by the first minute's return


def test_orders_only_fill_one_minute_after_their_decision(replayed):
    _, j, *_ = replayed
    o = j.query("SELECT * FROM orders WHERE forced=0 AND status IN ('filled','partial')")
    assert o.height > 0 and (o["fill_ts"] - o["decision_ts"]).unique().to_list() == [60]
    f = j.query("SELECT * FROM orders WHERE forced=1")
    assert (f["fill_ts"] == f["decision_ts"]).all()


def test_trades_reconcile_with_equity(replayed):
    """Sum of round-trip net P&L per strategy == change in account equity (nothing lost or invented)."""
    cfg, j, *_ = replayed
    trades = derive_trades(j.query("SELECT * FROM orders"), j.query("SELECT id, strategy, ts, symbol, score, features FROM decisions"))
    assert trades.height > 20
    last = j.query("SELECT strategy, equity FROM equity WHERE ts = (SELECT MAX(ts) FROM equity)")
    for r in last.iter_rows(named=True):
        pnl = trades.filter(pl.col("strategy") == r["strategy"])["net_pnl"].sum()
        assert pnl == pytest.approx(r["equity"] - cfg.sim.initial_cash, abs=1e-4)
    t = trades.filter(pl.col("strategy") == "eod_momentum")
    assert t.height and (t["hold_minutes"] <= 31).all() and t["forced_exit"].all()  # MOC exit
    assert t["entry_features"].null_count() == 0 and "ret_since_close" in json.loads(t["entry_features"][0])


def test_dataset_rows_have_features_and_labels_but_labels_stay_in_session(replayed):
    cfg, *_ = replayed
    df = pl.read_parquet(cfg.paths.dataset / "session=2024-01-17.parquet")
    assert {"ret_15", "ret_since_close", "vol_z", "y_net", "y_tb", "fwd_ret"} <= set(df.columns)
    assert df["symbol"].n_unique() == 5 and df.height == 5 * 390
    last_h = df.filter(pl.col("minute_of_session") >= 390 - 15)
    assert last_h["fwd_ret"].null_count() == last_h.height  # no peeking into the next session


def test_raw_news_is_stored_unlabeled(replayed):
    _, j, *_ = replayed
    n = j.query("SELECT * FROM news")
    assert n.height > 0 and set(n.columns) == {"id", "symbol", "created_at", "headline", "summary", "source"}


def test_split_in_universe_does_not_corrupt_features(replayed):
    """NVDA splits 10:1 on 2024-02-05 in the fixture config; the replay window ends before it, so
    check the forward-adjustment path directly on the stored bars."""
    from tradebot.data.calendar import sessions
    from tradebot.features.compute import compute_features

    cfg, j, *_ = replayed
    win = sessions("2024-01-08", "2024-01-12")
    bars = j.read_bars("synthetic", win["open_ts"][0], win["close_ts"][-1], ["SPY", "NVDA"])
    sp = pl.DataFrame({"symbol": ["NVDA"], "ex_date": [date(2024, 1, 10)], "ratio": [10.0]})
    raw = bars.filter(pl.col("symbol") == "NVDA")
    # pretend a 10:1 split on 01-10: the raw price drops 10x from that date
    split_bars = raw.with_columns(*[pl.when(pl.col("ts") >= pl.lit(datetime(2024, 1, 10, tzinfo=timezone.utc)).dt.cast_time_unit("us")).then(pl.col(c) / 10).otherwise(pl.col(c)).alias(c)
                                    for c in ["open", "high", "low", "close", "vwap"]])
    f = compute_features(pl.concat([split_bars, bars.filter(pl.col("symbol") == "SPY")]), win, sp, cfg.universe)
    r = f.filter(pl.col("symbol") == "NVDA")["ret_since_close"].drop_nulls().abs().max()
    assert r < 0.2  # no phantom -90% return across the split


def test_training_job_ran_and_registered_a_model(replayed):
    cfg, j, _, _, results = replayed
    assert [r["status"] for r in results] == ["done"], results
    jobs = j.query("SELECT status, result FROM training_jobs")
    assert jobs["status"].to_list() == ["done"]
    m = j.query("SELECT * FROM models")
    assert m.height == 1
    d = j.path.parent / m["path"][0]
    meta = json.loads((d / "meta.json").read_text())
    assert (d / "model.txt").exists() and meta["features"] and meta["metrics"]["rows"] > 100
    tr, va, te = (set(meta["sessions"][k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert max(tr) < min(va) and max(va) < min(te)  # chronological, with embargo sessions between
    last_train, first_val = date.fromisoformat(max(tr)), date.fromisoformat(min(va))
    assert (first_val - last_train).days >= 2


def test_candidate_model_becomes_a_shadow_paper_strategy(replayed):
    from datetime import datetime, timezone

    from tradebot.paper.pollers import ReplayPoller
    from tradebot.paper.runner import PaperRunner

    cfg, j, src, *_ = replayed
    r = PaperRunner(cfg, src, j, ReplayPoller(src, sorted(cfg.symbols)), now_fn=lambda: datetime.now(timezone.utc))
    r.prepare_session(date(2024, 1, 23))
    names = [s.strategy.name for s in r.slots]
    assert any(n.startswith("model:") for n in names) and len(names) == len(set(names))
    model = next(s for s in r.slots if s.strategy.name.startswith("model:"))
    assert model.account.pf.initial == cfg.sim.initial_cash and model.account.pf.cash == cfg.sim.initial_cash


def test_resume_after_a_crash_mid_session_matches_an_uninterrupted_run(tmp_path):
    from datetime import datetime, timezone

    from conftest import small_cfg
    from tradebot.data.sources import get_source
    from tradebot.paper.journal import Journal
    from tradebot.paper.pollers import ReplayPoller
    from tradebot.paper.runner import PaperRunner

    def make(sub):
        cfg = small_cfg(tmp_path / sub)
        src = get_source("synthetic", cfg)
        j = Journal(cfg.paths.db)
        return PaperRunner(cfg, src, j, ReplayPoller(src, sorted(cfg.symbols)), now_fn=lambda: datetime.now(timezone.utc)), j

    day = date(2024, 1, 8)
    clean, j1 = make("clean")
    clean.run_session(day)

    class Crash(Exception):
        pass

    n = {"k": 0}

    def boom(_):
        n["k"] += 1
        if n["k"] == 200:  # mid-session, with positions open
            raise Crash

    r1, j2 = make("crashy")
    with pytest.raises(Crash):
        r1.run_session(day, on_minute=boom)
    j2.close()
    r2, j2 = make("crashy")  # brand-new process, same journal
    r2.run_session(day)
    for q in ("SELECT COUNT(*) FROM equity", "SELECT COUNT(*) FROM orders", "SELECT COUNT(*) FROM decisions",
              "SELECT strategy, ROUND(equity, 6) FROM equity WHERE ts = (SELECT MAX(ts) FROM equity) ORDER BY strategy"):
        assert j1.conn.execute(q).fetchall() == j2.conn.execute(q).fetchall(), q


def test_second_process_cannot_use_the_same_journal(tmp_path):
    from tradebot.paper.journal import JournalLocked, ProcessLock

    with ProcessLock(tmp_path / ".lock"):
        with pytest.raises(JournalLocked):
            with ProcessLock(tmp_path / ".lock"):
                pass
    with ProcessLock(tmp_path / ".lock"):  # released afterwards
        pass
