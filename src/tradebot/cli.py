"""Command line entry point:  python -m tradebot <command>  (the Makefile wraps these).

--synthetic runs everything against the offline synthetic market in data_synth/ and runs_synth/,
so it never mixes with real data in data/ and runs/.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from tradebot.config import ROOT, Paths, TrackingCfg, load_config  # noqa: E402

log = logging.getLogger("tradebot")


def get_cfg(synthetic: bool):
    cfg = load_config()
    if synthetic:
        base = ROOT
        cfg.data.paths = Paths(**{k: v.replace("data", "data_synth", 1) for k, v in Paths().model_dump().items()}).resolve(base)
        cfg.train.tracking = TrackingCfg(
            mlflow_uri=str((base / "runs_synth/mlruns").resolve()), trials_ledger=str((base / "runs_synth/trials.jsonl").resolve())
        )
    return cfg


def _symbols(cfg, args) -> list[str]:
    if getattr(args, "symbols", None):
        return [s.strip().upper() for s in args.symbols.split(",")]
    return cfg.data.synthetic.symbols if args.synthetic else cfg.universe.symbols


def cmd_ingest(cfg, args):
    from tradebot.data.ingest import ingest, resolve_range
    from tradebot.data.sources import get_source

    src = get_source("synthetic" if args.synthetic else "alpaca", cfg)
    s, e = resolve_range(cfg, args.synthetic)
    syms = _symbols(cfg, args)
    log.info("ingest %d symbols %s -> %s from %s", len(syms), s, e, src.name)
    return ingest(cfg, src, syms, s, e, news=not args.no_news)


def cmd_clean(cfg, args):
    from tradebot.data.ingest import build_clean, resolve_range

    s, e = resolve_range(cfg, args.synthetic)
    rep = build_clean(cfg, _symbols(cfg, args), s, e)
    return {"hard_errors": rep["hard_errors"], "coverage_failures": rep["coverage_failures"], "snapshot": rep["snapshot"],
            "news": rep.get("news"), "report": str(Path(cfg.data.paths.clean) / "_validation.json")}


def _labeler(cfg, name: str):
    from tradebot.llm.label_news import HaikuBatchLabeler, OllamaLabeler, SyntheticLabeler

    n = cfg.data.news
    if name == "synthetic":
        return SyntheticLabeler()
    if name == "ollama":
        return OllamaLabeler(n.ollama_model, n.prompt_version)
    from tradebot.data.sources.alpaca import _load_dotenv

    _load_dotenv()
    return HaikuBatchLabeler(n.haiku_model, n.prompt_version)


def cmd_label(cfg, args):
    from tradebot.data.store import write_snapshot
    from tradebot.llm.label_news import label_store

    name = args.labeler or ("synthetic" if args.synthetic else cfg.data.news.labeler)
    info = label_store(cfg, _labeler(cfg, name), dry_run=args.dry_run)
    if not args.dry_run:
        info["snapshot"] = write_snapshot(cfg.data.paths.clean, cfg.data.paths.snapshots)
    return info


def cmd_agreement(cfg, args):
    """Label a random sample with a second labeler (default Ollama) and compare to stored labels."""
    import polars as pl

    from tradebot.llm.label_news import agreement

    clean = Path(cfg.data.paths.clean)
    news = pl.read_parquet(clean / "news.parquet").sample(n=args.sample, seed=1, shuffle=True)
    other = _labeler(cfg, args.labeler or "ollama").label(news).labels
    stored = pl.read_parquet(clean / "news_labels.parquet").filter(pl.col("model") != other["model"][0] if other.height else True)
    return agreement(stored, other)


def cmd_features(cfg, args):
    from tradebot.features.build import build_features

    return build_features(cfg, _symbols(cfg, args) if args.symbols else None)


def cmd_backtest(cfg, args):
    import numpy as np

    from tradebot.features.build import arrays_from_store
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import HoldingSignal
    from tradebot.train.loop import sizing
    from tradebot.train.metrics import summarize

    t0 = time.time()
    m = arrays_from_store(cfg, ["ret_15"])
    ref = float(np.nanmedian(m.sigma))
    entry = np.nan_to_num(m.extra["ret_15"]) > cfg.train.baselines.momentum_threshold
    res = Simulator(cfg.sim, m).run(HoldingSignal(entry, cfg.train.policy.hold_minutes, sizing(cfg, m.sigma, ref)), check_every=50)
    out = summarize(res, cfg.sim.initial_cash)
    out["seconds"] = round(time.time() - t0, 1)
    out["bars"], out["symbols"] = m.T, m.N
    return out


def cmd_train(cfg, args):
    from tradebot.train.loop import walk_forward

    s = walk_forward(cfg, label=args.label, max_folds=args.max_folds, note=args.note or "")
    s.pop("folds_detail", None)
    return s


def cmd_eod(cfg, args):
    from tradebot.niches.eod import run_eod

    s = run_eod(cfg, max_folds=args.max_folds)
    s.pop("folds_detail", None)
    s["report"] = str(Path(cfg.train.tracking.trials_ledger).parent / "eod_report.md")
    return s


def cmd_readiness(cfg, args):
    from tradebot.checks.readiness import run_readiness

    rep = run_readiness(cfg, synthetic=args.synthetic, fresh_clone=args.fresh_clone, quick=args.quick)
    return {"passed": rep["passed"], "failed": [c["name"] for c in rep["checks"] if not c["ok"]], "report": rep["report_path"]}


def cmd_status(cfg, args):
    from tradebot.data.store import current_snapshot_hash

    clean = Path(cfg.data.paths.clean)
    v = clean / "_validation.json"
    return {"snapshot": current_snapshot_hash(clean), "validation": json.loads(v.read_text())["coverage_failures"] if v.exists() else None}


COMMANDS = {
    "ingest": cmd_ingest,
    "clean": cmd_clean,
    "label": cmd_label,
    "agreement": cmd_agreement,
    "features": cmd_features,
    "backtest": cmd_backtest,
    "train": cmd_train,
    "eod": cmd_eod,
    "readiness": cmd_readiness,
    "status": cmd_status,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tradebot")
    p.add_argument("command", choices=sorted(COMMANDS))
    p.add_argument("--synthetic", action="store_true", help="use the offline synthetic market (data_synth/)")
    p.add_argument("--symbols", help="comma-separated subset")
    p.add_argument("--no-news", action="store_true")
    p.add_argument("--labeler", choices=["haiku", "ollama", "synthetic"])
    p.add_argument("--dry-run", action="store_true", help="label: estimate cost only")
    p.add_argument("--sample", type=int, default=500)
    p.add_argument("--label", default="y_net")
    p.add_argument("--max-folds", type=int)
    p.add_argument("--note")
    p.add_argument("--fresh-clone", action="store_true")
    p.add_argument("--quick", action="store_true", help="readiness: fewer random draws (for CI)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = get_cfg(args.synthetic)
    out = COMMANDS[args.command](cfg, args)
    print(json.dumps(out, indent=1, default=str))
    if args.command == "readiness" and not out["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
