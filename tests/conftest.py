import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest  # noqa: E402

from tradebot.config import load_config  # noqa: E402


def small_cfg(base):
    cfg = load_config(base=base, synthetic=True)
    p = cfg.paper
    p.synthetic.start, p.synthetic.end = "2023-12-01", "2024-02-29"
    p.synthetic.symbols = ["SPY", "QQQ", "XLK", "AAPL", "NVDA"]
    p.synthetic.split.date = "2024-02-05"
    p.warmup_sessions = 6
    p.pipeline.min_sessions = 11
    p.pipeline.retrain_every_sessions = 100
    p.pipeline.valid_sessions = 2
    p.pipeline.lgbm["num_boost_round"] = 40
    p.pipeline.sample_stride_minutes = 10
    for s in p.strategies:
        if s.kind == "eod_momentum":
            s.params["symbols"] = ["SPY", "QQQ"]
    return cfg


@pytest.fixture(scope="session")
def replayed(tmp_path_factory):
    """A 14-session offline replay (5 symbols) run end to end once: trade, finalize, queue, train."""
    from datetime import datetime, timezone

    from tradebot.data.calendar import sessions
    from tradebot.data.sources import get_source
    from tradebot.paper.finalize import finalize_session
    from tradebot.paper.journal import Journal
    from tradebot.paper.pollers import ReplayPoller
    from tradebot.paper.runner import PaperRunner
    from tradebot.pipeline.queue import maybe_enqueue_training, run_all

    cfg = small_cfg(tmp_path_factory.mktemp("paper"))
    src = get_source("synthetic", cfg)
    j = Journal(cfg.paths.db)
    runner = PaperRunner(cfg, src, j, ReplayPoller(src, sorted(cfg.symbols)), now_fn=lambda: datetime.now(timezone.utc))
    todo = sessions("2024-01-02", "2024-01-22")["session"].to_list()
    assert len(todo) == 14
    results = []
    for s in todo:
        runner.run_session(s)
        finalize_session(cfg, src, j, s)
        maybe_enqueue_training(cfg, j)
    results = run_all(cfg, j)
    return cfg, j, src, todo, results
