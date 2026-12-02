"""Performance reporting from the journal (works while sessions are still accumulating)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np
import polars as pl

from tradebot.paper.finalize import derive_trades
from tradebot.pipeline.dataset import usable_sessions
from tradebot.pipeline.registry import list_models


def daily_table(cfg, j) -> pl.DataFrame:
    """strategy, session, start_equity, end_equity, pnl, ret_bps (end of day equity vs previous day's)."""
    eq = j.query("SELECT strategy, session, ts, equity FROM equity ORDER BY strategy, ts")
    if eq.is_empty():
        return pl.DataFrame(schema={"strategy": pl.String, "session": pl.String, "start_equity": pl.Float64, "end_equity": pl.Float64, "pnl": pl.Float64, "ret_bps": pl.Float64})
    init = {s.name: (s.initial_cash or cfg.sim.initial_cash) for s in cfg.paper.strategies}
    d = eq.group_by(["strategy", "session"], maintain_order=True).agg(pl.col("equity").last().alias("end_equity")).sort("strategy", "session")
    d = d.with_columns(pl.col("end_equity").shift(1).over("strategy").alias("start_equity"))
    d = d.with_columns(pl.col("start_equity").fill_null(pl.col("strategy").replace_strict(init, default=cfg.sim.initial_cash, return_dtype=pl.Float64)))
    return d.with_columns((pl.col("end_equity") - pl.col("start_equity")).alias("pnl"), (1e4 * (pl.col("end_equity") / pl.col("start_equity") - 1)).alias("ret_bps"))


def strategy_stats(cfg, j) -> pl.DataFrame:
    d = daily_table(cfg, j)
    trades = derive_trades(j.query("SELECT * FROM orders"), j.query("SELECT id, strategy, ts, symbol, score, features FROM decisions"))
    rows = []
    for (s,), g in d.group_by("strategy", maintain_order=True):
        r = g["ret_bps"].to_numpy() / 1e4
        eq = g["end_equity"].to_numpy()
        peak = np.maximum.accumulate(np.r_[g["start_equity"][0], eq])
        dd = float(np.min(np.r_[g["start_equity"][0], eq] / peak - 1))
        t = trades.filter(pl.col("strategy") == s)
        sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        rows.append({
            "strategy": s, "sessions": g.height, "total_return_pct": 100 * (eq[-1] / g["start_equity"][0] - 1), "avg_day_bps": 1e4 * float(r.mean()),
            "sharpe_ann": float(r.mean() / sd * math.sqrt(252)) if sd > 0 else None, "max_drawdown_pct": 100 * dd,
            "trades": t.height, "win_rate": float((t["net_pnl"] > 0).mean()) if t.height else None,
            "avg_trade_bps": float(t["ret_bps"].mean()) if t.height else None, "fees": float(t["fees"].sum()) if t.height else 0.0,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def inventory(cfg, j) -> dict:
    pc = cfg.paper.pipeline
    n_bars = j.conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    fin = j.sessions_with_status("finalized")
    usable = usable_sessions(cfg)
    jobs = j.query("SELECT status, COUNT(*) AS n FROM training_jobs GROUP BY status")
    return {"bars": n_bars, "news": j.conn.execute("SELECT COUNT(*) FROM news").fetchone()[0],
            "finalized_sessions": len(fin), "first": str(fin[0]) if fin else None, "last": str(fin[-1]) if fin else None,
            "usable_training_sessions": len(usable), "sessions_until_first_training": max(0, pc.min_sessions - len(usable)),
            "jobs": {r["status"]: r["n"] for r in jobs.iter_rows(named=True)}}


def build_report(cfg, j, last: int | None = None) -> tuple[dict, str]:
    stats = strategy_stats(cfg, j)
    inv = inventory(cfg, j)
    days = daily_table(cfg, j)
    models = list_models(j)
    md = [f"# Paper trading report ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
          "All results are simulated fills on real market data (no real orders, no real money).",
          "Few sessions means high variance: do not read much into any single number early on.", "",
          "## Data collected", "", "```", json.dumps(inv, indent=1), "```", ""]
    if stats.height:
        md += ["## Strategies", "", _md(stats), ""]
        keep = days["session"].unique().sort().tail(last or 10)
        recent = days.filter(pl.col("session").is_in(keep.implode()))
        if recent.height:
            piv = recent.pivot(on="strategy", index="session", values="ret_bps").sort("session")
            md += [f"## Daily return (bps), last {last or 10} sessions", "", _md(piv), ""]
    else:
        md += ["No sessions recorded yet.", ""]
    if models.height:
        md += ["## Models from the training pipeline", ""]
        rows = []
        for r in models.iter_rows(named=True):
            m = json.loads(r["metrics"])
            rows.append({"model": r["id"], "status": r["status"], "holdout_ic": m.get("ic"), "policy_net_bps": m.get("policy_net_bps"),
                         "trades": m.get("trades"), "beats_baselines": m.get("beats_baselines")})
        md += [_md(pl.DataFrame(rows)), ""]
    return {"inventory": inv, "strategies": stats.to_dicts()}, "\n".join(md)


def _md(df: pl.DataFrame) -> str:
    def fmt(v):
        return "" if v is None else (f"{v:,.2f}" if isinstance(v, float) else str(v))

    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows())
