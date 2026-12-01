import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest  # noqa: E402

from tradebot.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """A small synthetic market run end to end once per test session (8 months, 5 symbols)."""
    from tradebot.data.ingest import build_clean, ingest, resolve_range
    from tradebot.data.sources import get_source
    from tradebot.data.store import write_snapshot
    from tradebot.features.build import build_features
    from tradebot.llm.label_news import SyntheticLabeler, label_store

    base = tmp_path_factory.mktemp("synth")
    cfg = load_config(base=base)
    cfg.data.synthetic.start, cfg.data.synthetic.end = "2023-11-01", "2024-08-30"
    cfg.data.synthetic.symbols = ["SPY", "QQQ", "XLK", "AAPL", "NVDA"]
    cfg.data.synthetic.split.date = "2024-06-10"
    sp = cfg.train.splits
    sp.train_months, sp.val_months, sp.test_months, sp.step_months, sp.vault_months = 5, 1, 1, 1, 1
    cfg.train.baselines.random_seeds = 2
    cfg.train.lgbm["num_boost_round"] = 60
    src = get_source("synthetic", cfg)
    s, e = resolve_range(cfg, True)
    syms = cfg.data.synthetic.symbols
    ingest(cfg, src, syms, s, e, progress=False)
    build_clean(cfg, syms, s, e)
    label_store(cfg, SyntheticLabeler())
    write_snapshot(cfg.data.paths.clean, cfg.data.paths.snapshots)
    build_features(cfg)
    return cfg
