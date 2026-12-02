"""Command line entry point:  python -m tradebot <command>  (the Makefile wraps these).

--synthetic runs against an offline fake market and writes to data_synth/, never mixing with real data.
Nothing here can place an order: the only broker is the local paper account.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

from tradebot.config import load_config

log = logging.getLogger("tradebot")
UTC = timezone.utc


def _journal(cfg):
    from tradebot.paper.journal import Journal

    return Journal(cfg.paths.db)


def _sleep_until(target: datetime, what: str, chunk: float = 300.0) -> None:
    log.info("waiting for %s at %s UTC", what, target.strftime("%Y-%m-%d %H:%M"))
    while (left := (target - datetime.now(UTC)).total_seconds()) > 0:
        time.sleep(min(chunk, left))


# ------------------------------------------------------------------ commands
def cmd_doctor(cfg, args):
    from tradebot.data.sources import get_source
    from tradebot.paper.runner import next_session

    from tradebot.data.sources.alpaca import _load_dotenv

    _load_dotenv()
    out = {"feed": cfg.paper.feed, "symbols": len(cfg.symbols), "data_dir": str(cfg.paths.base)}
    out["keys_in_env"] = bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))
    now = datetime.now(UTC)
    s, o, c = next_session(now)
    out["next_session"] = {"session": str(s), "open_utc": o.isoformat(), "close_utc": c.isoformat(), "open_now": o <= now < c}
    if not out["keys_in_env"]:
        out["problem"] = "ALPACA_API_KEY / ALPACA_SECRET_KEY missing: copy .env.example to .env and fill them in"
        return out
    src = get_source("alpaca", cfg)
    bars = src.fetch_bars(["SPY"], now - timedelta(days=5), now - timedelta(minutes=16 if cfg.paper.feed == "sip" else 1))
    out["spy_bars_last_5_days"] = bars.height
    if bars.height:
        last = bars["ts"].max()
        out["latest_spy_bar_utc"] = last.isoformat()
        out["latest_bar_age_minutes"] = round((now - last).total_seconds() / 60, 1)
    news = src.fetch_news(["SPY"], now - timedelta(days=3), now)
    out["news_items_3d"] = news.height
    j = _journal(cfg)
    out["journal"] = {"bars": j.conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0], "finalized_sessions": len(j.sessions_with_status("finalized"))}
    return out


def cmd_run(cfg, args):
    """The live paper-trading daemon: wait for the open, trade the session, finalize, queue/run training."""
    from tradebot.data.sources import get_source
    from tradebot.paper.finalize import finalize_session
    from tradebot.paper.pollers import LivePoller
    from tradebot.paper.runner import PaperRunner, next_session
    from tradebot.pipeline.queue import maybe_enqueue_training, run_all

    src = get_source("alpaca", cfg)
    j = _journal(cfg)
    runner = PaperRunner(cfg, src, j, LivePoller(src, sorted(cfg.symbols)))
    done = []
    while True:
        now = datetime.now(UTC)
        session, open_ts, close_ts = next_session(now)
        if args.once and (open_ts - now) > timedelta(hours=args.max_wait_hours):
            return {"sessions": done, "note": f"next session {session} opens in more than {args.max_wait_hours}h; exiting (--once)"}
        if j.session_status(session) == "finalized":
            _sleep_until(close_ts + timedelta(minutes=1), f"end of {session}")
            continue
        _sleep_until(open_ts - timedelta(minutes=5), f"open of {session}")
        runner.run_session(session)
        finalize_session(cfg, src, j, session)
        job = maybe_enqueue_training(cfg, j)
        res = run_all(cfg, j) if not args.no_train else []
        done.append({"session": str(session), "queued_job": job, "trained": [r.get("model_id") for r in res if r["status"] == "done"]})
        log.info("session %s complete", session)
        if args.once:
            return {"sessions": done}


def cmd_replay(cfg, args):
    """Run the whole paper pipeline offline on the synthetic market, as fast as possible."""
    import polars as pl

    from tradebot.data.calendar import sessions as cal_sessions
    from tradebot.data.sources import get_source
    from tradebot.paper.finalize import finalize_session
    from tradebot.paper.pollers import ReplayPoller
    from tradebot.paper.runner import PaperRunner
    from tradebot.pipeline.queue import maybe_enqueue_training, run_all

    src = get_source("synthetic", cfg)
    j = _journal(cfg)
    syms = sorted(cfg.symbols)
    runner = PaperRunner(cfg, src, j, ReplayPoller(src, syms), now_fn=lambda: datetime.now(UTC))
    todo = cal_sessions(args.start, args.end)["session"].to_list()
    todo = [s for s in todo if j.session_status(s) != "finalized"]
    t0, trained = time.time(), []
    for s in todo:
        runner.run_session(s)
        finalize_session(cfg, src, j, s)
        maybe_enqueue_training(cfg, j)
        if not args.no_train:
            trained += [r for r in run_all(cfg, j) if r["status"] == "done"]
        log.info("replayed %s (%.0fs elapsed)", s, time.time() - t0)
    _ = pl
    return {"sessions_replayed": len(todo), "seconds": round(time.time() - t0, 1), "models_trained": [t["model_id"] for t in trained]}


def cmd_finalize(cfg, args):
    from tradebot.data.sources import get_source
    from tradebot.paper.finalize import finalize_session

    src = get_source("synthetic" if args.synthetic else "alpaca", cfg)
    j = _journal(cfg)
    if args.session:
        todo = [date.fromisoformat(args.session)]
    else:
        todo = j.sessions_with_status("finalized") if args.all else [s for s in _open_sessions(j)]
    return {str(s): finalize_session(cfg, src, j, s, reconcile=not args.no_reconcile)["dataset_rows"] for s in todo}


def _open_sessions(j) -> list[date]:
    rows = j.conn.execute("SELECT DISTINCT session FROM equity ORDER BY session").fetchall()
    return [date.fromisoformat(r[0]) for r in rows if j.session_status(date.fromisoformat(r[0])) != "finalized"]


def cmd_train(cfg, args):
    from tradebot.pipeline.queue import enqueue, maybe_enqueue_training, run_all

    j = _journal(cfg)
    queued = enqueue(j, trigger="manual") if args.enqueue else maybe_enqueue_training(cfg, j)
    return {"queued": queued, "results": run_all(cfg, j)}


def cmd_models(cfg, args):
    from tradebot.pipeline.registry import list_models, set_status

    j = _journal(cfg)
    if args.retire:
        set_status(j, args.retire, "retired")
    return [{**r, "metrics": json.loads(r["metrics"])} for r in list_models(j).iter_rows(named=True)]


def cmd_report(cfg, args):
    from tradebot.paper.reports import build_report

    j = _journal(cfg)
    data, md = build_report(cfg, j, args.last)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.reports / f"report_{datetime.now(UTC):%Y%m%d_%H%M}.md"
    path.write_text(md)
    print(md)
    return {"report": str(path)}


def cmd_export(cfg, args):
    from tradebot.pipeline.export import export_bundle

    return export_bundle(cfg, _journal(cfg), args.out)


def cmd_status(cfg, args):
    from tradebot.paper.reports import inventory

    j = _journal(cfg)
    st = j.query("SELECT strategy, session, ts, state FROM account_state")
    accts = {r["strategy"]: {"session": r["session"], "cash": round(json.loads(r["state"])["cash"], 2),
                             "open_positions": json.loads(r["state"])["pos"]} for r in st.iter_rows(named=True)}
    return {"inventory": inventory(cfg, j), "accounts": accts}


COMMANDS = {"doctor": cmd_doctor, "run": cmd_run, "replay": cmd_replay, "finalize": cmd_finalize, "train": cmd_train, "models": cmd_models,
            "report": cmd_report, "export": cmd_export, "status": cmd_status}


WRITERS = {"run", "replay", "finalize", "train", "models"}  # commands that write the journal: one at a time


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tradebot", description="Paper trading on real market data, with a journal and a training queue.")
    p.add_argument("--synthetic", action="store_true", help="use the offline fake market and data_synth/")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check keys, data feed, calendar, journal")
    r = sub.add_parser("run", help="live paper-trading daemon")
    r.add_argument("--once", action="store_true", help="trade one session, then exit")
    r.add_argument("--max-wait-hours", type=float, default=14.0, help="with --once: give up if the next open is further away")
    r.add_argument("--no-train", action="store_true", help="queue training jobs but do not run them")
    rp = sub.add_parser("replay", help="offline synthetic replay of many sessions (implies --synthetic)")
    rp.add_argument("--start", default="2024-02-01")
    rp.add_argument("--end", default="2024-04-30")
    rp.add_argument("--no-train", action="store_true")
    f = sub.add_parser("finalize", help="(re)build a session's dataset, trades and summary")
    f.add_argument("--session")
    f.add_argument("--all", action="store_true", help="redo every finalized session (e.g. after a feature change)")
    f.add_argument("--no-reconcile", action="store_true")
    t = sub.add_parser("train", help="run queued training jobs (queues one first if due)")
    t.add_argument("--enqueue", action="store_true", help="force a new job now")
    m = sub.add_parser("models", help="list trained models")
    m.add_argument("--retire", metavar="MODEL_ID")
    rep = sub.add_parser("report", help="performance report")
    rep.add_argument("--last", type=int, help="sessions in the daily table")
    e = sub.add_parser("export", help="write the handoff bundle for the research/live projects")
    e.add_argument("--out")
    sub.add_parser("status", help="data inventory and account states")
    return p


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose or args.command in ("run", "replay") else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    synthetic = args.synthetic or args.command == "replay"
    args.synthetic = synthetic
    cfg = load_config(synthetic=synthetic)
    if args.command in WRITERS:
        from tradebot.paper.journal import JournalLocked, ProcessLock

        try:
            with ProcessLock(cfg.paths.base / ".lock"):
                out = COMMANDS[args.command](cfg, args)
        except JournalLocked as e:
            print(json.dumps({"problem": str(e)}, indent=1))
            return 1
    else:
        out = COMMANDS[args.command](cfg, args)
    if args.command != "report":
        print(json.dumps(out, indent=1, default=str))
    return 1 if isinstance(out, dict) and out.get("problem") else 0


if __name__ == "__main__":
    sys.exit(main())
