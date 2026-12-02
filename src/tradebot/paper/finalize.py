"""End-of-session housekeeping: reconcile bars, build the session's training rows, derive trades,
summarize every account, export Parquet, and (if due) queue a training job."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta

import polars as pl

from tradebot.data.calendar import sessions
from tradebot.data.store import sha256_file, write_parquet_atomic
from tradebot.features.compute import compute_features, feature_version_hash
from tradebot.features.groups import default_registry

log = logging.getLogger("tradebot.finalize")


def label_cfg(cfg) -> dict:
    p = cfg.paper.pipeline
    return {"horizon": p.horizon_minutes, "cost_bps": p.cost_bps, "barrier_k": p.barrier_k}


def current_version_hash(cfg) -> str:
    return feature_version_hash(default_registry(), label_cfg(cfg))


def _session_window(cfg, session: date) -> pl.DataFrame:
    return sessions(session - timedelta(days=45), session).tail(cfg.paper.warmup_sessions + 1)


def build_session_dataset(cfg, j, session: date, feed: str) -> pl.DataFrame:
    """Features + forward labels for every symbol and minute of `session` (labels never leave the session)."""
    win = _session_window(cfg, session)
    bars = j.read_bars(feed, win["open_ts"][0], win["close_ts"][-1], sorted(cfg.symbols))
    if bars.is_empty():
        return pl.DataFrame()
    feats = compute_features(bars, win, j.read_splits(), cfg.universe, labels=label_cfg(cfg))
    return feats.filter(pl.col("session") == session) if feats.height else feats


def derive_trades(orders: pl.DataFrame, decisions: pl.DataFrame) -> pl.DataFrame:
    """Round trips (flat -> position -> flat) per strategy and symbol, with the features seen at entry."""
    cols = ["strategy", "session", "symbol", "side", "qty", "entry_ts", "exit_ts", "entry_decision_ts", "entry_price", "exit_price",
            "gross_pnl", "fees", "net_pnl", "ret_bps", "hold_minutes", "forced_exit", "entry_score", "entry_features"]
    schema = {"strategy": pl.String, "session": pl.String, "symbol": pl.String, "side": pl.Int64, "qty": pl.Float64, "entry_ts": pl.Int64,
              "exit_ts": pl.Int64, "entry_decision_ts": pl.Int64, "entry_price": pl.Float64, "exit_price": pl.Float64, "gross_pnl": pl.Float64,
              "fees": pl.Float64, "net_pnl": pl.Float64, "ret_bps": pl.Float64, "hold_minutes": pl.Float64, "forced_exit": pl.Boolean,
              "entry_score": pl.Float64, "entry_features": pl.String}
    fills = orders.filter(pl.col("qty_filled") != 0).sort("strategy", "symbol", "fill_ts", "id") if orders.height else orders
    out = []
    dec = {}
    for r in decisions.iter_rows(named=True):
        dec[(r["strategy"], r["symbol"], r["ts"])] = r
    if fills.height:
        for (strat, sym), g in fills.group_by(["strategy", "symbol"], maintain_order=True):
            pos, cur = 0.0, None
            for r in g.iter_rows(named=True):
                q, px, fee = r["qty_filled"], r["fill_price"], r["fee"] or 0.0
                if pos == 0:
                    cur = {"side": 1 if q > 0 else -1, "entry_ts": r["fill_ts"], "dts": r["decision_ts"], "buy_q": 0.0, "sell_q": 0.0,
                           "buy_v": 0.0, "sell_v": 0.0, "fees": 0.0, "maxq": 0.0, "session": r["session"]}
                cur["fees"] += fee
                if q > 0:
                    cur["buy_q"] += q
                    cur["buy_v"] += q * px
                else:
                    cur["sell_q"] += -q
                    cur["sell_v"] += -q * px
                pos += q
                cur["maxq"] = max(cur["maxq"], abs(pos))
                if abs(pos) < 1e-9:
                    side = cur["side"]
                    e_q, x_q = (cur["buy_q"], cur["sell_q"]) if side == 1 else (cur["sell_q"], cur["buy_q"])
                    e_v, x_v = (cur["buy_v"], cur["sell_v"]) if side == 1 else (cur["sell_v"], cur["buy_v"])
                    gross = (x_v - e_v) if side == 1 else (e_v - x_v)
                    d = dec.get((strat, sym, cur["dts"]), {})
                    out.append({"strategy": strat, "session": cur["session"], "symbol": sym, "side": side, "qty": cur["maxq"],
                                "entry_ts": cur["entry_ts"], "exit_ts": r["fill_ts"], "entry_decision_ts": cur["dts"],
                                "entry_price": e_v / e_q, "exit_price": x_v / x_q, "gross_pnl": gross, "fees": cur["fees"],
                                "net_pnl": gross - cur["fees"], "ret_bps": 1e4 * gross / e_v if e_v else 0.0,
                                "hold_minutes": (r["fill_ts"] - cur["entry_ts"]) / 60.0, "forced_exit": bool(r["forced"]),
                                "entry_score": d.get("score"), "entry_features": d.get("features")})
                    pos, cur = 0.0, None
    return pl.DataFrame(out, schema=schema) if out else pl.DataFrame(schema=schema)


def summarize_accounts(j, session: date) -> dict:
    s = str(session)
    eq = j.query("SELECT strategy, ts, equity FROM equity WHERE session=? ORDER BY strategy, ts", (s,))
    out = {}
    if eq.is_empty():
        return out
    orders = j.query("SELECT strategy, qty_filled, fee, status FROM orders WHERE session=?", (s,))
    for (strat,), g in eq.group_by("strategy", maintain_order=True):
        start, end = g["equity"][0], g["equity"][-1]
        o = orders.filter(pl.col("strategy") == strat) if orders.height else orders
        out[strat] = {"start_equity": start, "end_equity": end, "pnl": end - start, "ret_bps": 1e4 * (end / start - 1) if start else 0.0,
                      "orders": int(o.filter(pl.col("qty_filled") != 0).height) if o.height else 0,
                      "fees": float(o["fee"].sum()) if o.height else 0.0}
    return out


def export_session_tables(cfg, j, session: date, feed: str) -> dict:
    s = str(session)
    root = cfg.paths.parquet
    info = {}
    orders = j.query("SELECT * FROM orders WHERE session=?", (s,))
    decisions = j.query("SELECT * FROM decisions WHERE session=?", (s,))
    tables = {"orders": orders, "decisions": decisions, "equity": j.query("SELECT * FROM equity WHERE session=?", (s,)),
              "trades": derive_trades(orders, decisions)}
    win = _session_window(cfg, session).filter(pl.col("session") == session)
    bars = j.read_bars(feed, win["open_ts"][0], win["close_ts"][0], sorted(cfg.symbols)) if win.height else pl.DataFrame()
    tables["bars"] = bars
    news = j.query("SELECT * FROM news WHERE created_at >= ? AND created_at < ?", (int(win["open_ts"][0].timestamp()) - 18 * 3600, int(win["close_ts"][0].timestamp()))) if win.height else pl.DataFrame()
    tables["news"] = news
    for name, df in tables.items():
        if df.height:
            write_parquet_atomic(df, root / name / f"session={s}.parquet")
        info[name] = df.height
    return info


def finalize_session(cfg, src, j, session: date, reconcile: bool = True) -> dict:
    """Idempotent: safe to re-run for any session whose bars are in the journal."""
    feed = "synthetic" if cfg.synthetic_mode else cfg.paper.feed
    win = _session_window(cfg, session).filter(pl.col("session") == session)
    if win.is_empty():
        raise ValueError(f"{session} is not a trading session")
    o, c = win["open_ts"][0], win["close_ts"][0]
    if reconcile and cfg.paper.reconcile and not cfg.synthetic_mode:
        try:
            fresh = src.fetch_bars(sorted(cfg.symbols), o, c)
            n = j.upsert_bars(fresh, feed)
            j.commit()
            log.info("reconciled %d bars for %s", n, session)
        except Exception as e:
            log.warning("reconcile failed for %s (keeping live bars): %s", session, e)
    if cfg.paper.capture_news:
        try:
            j.upsert_news(src.fetch_news(sorted(cfg.symbols), o - timedelta(hours=18), c))
            j.commit()
        except Exception as e:
            log.warning("news fetch failed for %s: %s", session, e)
    ds = build_session_dataset(cfg, j, session, feed)
    ddir = cfg.paths.dataset
    manifest_p = ddir / "_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    if ds.height:
        sha = write_parquet_atomic(ds, ddir / f"session={session}.parquet")
        manifest[str(session)] = {"rows": ds.height, "symbols": ds["symbol"].n_unique(), "sha256": sha,
                                  "version_hash": current_version_hash(cfg), "labels": label_cfg(cfg), "feed": feed}
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        manifest_p.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    exported = export_session_tables(cfg, j, session, feed)
    summary = {"accounts": summarize_accounts(j, session), "dataset_rows": ds.height, "exported": exported}
    j.set_session(session, "finalized", summary)
    log.info("finalized %s: %s", session, {k: round(v["pnl"], 2) for k, v in summary["accounts"].items()})
    return summary


_ = (sha256_file, datetime)
