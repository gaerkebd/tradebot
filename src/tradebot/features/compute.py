"""Feature computation from raw minute bars (the same code path for live decisions and the nightly dataset).

Live: `compute_features(..., upto=ts)` and take the row at ts. Nightly: no `upto`, add labels.
The registry's leakage probe guarantees both give identical values for a given (symbol, ts).
"""
from __future__ import annotations

import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor

import polars as pl

from tradebot.data.calendar import attach_session
from tradebot.data.corporate import forward_adjust
from tradebot.features.groups import default_registry, g_returns
from tradebot.features.labels import LABEL_COLS, add_labels
from tradebot.features.panel import to_panel
from tradebot.features.registry import Inputs, Registry

META_COLS = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "close_ts", "filled",
             "open", "high", "low", "close", "volume"]


def market_context(panels: dict[str, pl.DataFrame], universe) -> pl.DataFrame:
    """Per-minute ETF returns shared by every symbol: SPY/QQQ and each sector ETF's 15-min return."""
    sectors = sorted({s for s in universe.stocks.values()})
    ctx = None
    for etf in dict.fromkeys(["SPY", "QQQ", *sectors]):
        p = panels.get(etf)
        if p is None or p.is_empty():
            continue
        r = g_returns(p, None).select("ts", "ret_5", "ret_15")
        if etf == "SPY":
            r = r.rename({"ret_5": "spy_ret_5", "ret_15": "spy_ret_15"})
        elif etf == "QQQ":
            r = r.select("ts", pl.col("ret_15").alias("qqq_ret_15"))
        else:
            r = r.select("ts", pl.col("ret_15").alias(f"sec_{etf}_ret_15"))
        ctx = r if ctx is None else ctx.join(r, on="ts", how="full", coalesce=True)
    if ctx is None:
        raise RuntimeError("no ETF data for market context (need at least SPY)")
    for c in ["spy_ret_5", "spy_ret_15", "qqq_ret_15"]:
        if c not in ctx.columns:
            ctx = ctx.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return ctx.sort("ts")


def build_panels(bars: pl.DataFrame, sess: pl.DataFrame, splits: pl.DataFrame, upto=None) -> dict[str, pl.DataFrame]:
    """Filled, split-adjusted minute panels per symbol. `upto` drops everything after that bar start."""
    b = attach_session(bars, sess)
    if b.is_empty():
        return {}
    panel = forward_adjust(to_panel(b, sess), splits).drop("factor")
    if upto is not None:
        panel = panel.filter(pl.col("ts") <= upto)
    return {k[0]: v for k, v in panel.partition_by("symbol", as_dict=True, maintain_order=True).items()}


def compute_features(bars: pl.DataFrame, sess: pl.DataFrame, splits: pl.DataFrame, universe, upto=None,
                     labels: dict | None = None, reg: Registry | None = None, workers: int = 4) -> pl.DataFrame:
    """Long frame (symbol, ts, meta, features[, labels]) for every symbol in `bars`.

    labels: {"horizon": int, "cost_bps": float, "barrier_k": float} to append forward-looking targets.
    """
    reg = reg or default_registry()
    panels = build_panels(bars, sess, splits, upto)
    if not panels:
        return pl.DataFrame()
    ctx = market_context(panels, universe)
    keep = META_COLS + reg.columns

    def one(item) -> pl.DataFrame:
        sym, p = item
        df = reg.compute(Inputs(panel=p, market=ctx, sessions=sess, sector=universe.sector_of(sym)))
        cols = keep
        if labels:
            df = add_labels(df, labels["horizon"], labels["cost_bps"], labels["barrier_k"])
            cols = keep + LABEL_COLS
        return df.select(cols).with_columns([pl.col(c).cast(pl.Float32) for c in reg.columns])

    items = list(panels.items())
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:  # polars releases the GIL
            out = list(ex.map(one, items))
    else:
        out = [one(i) for i in items]
    return pl.concat(out).sort("symbol", "ts")


def feature_version_hash(reg: Registry | None = None, label_cfg: dict | None = None) -> str:
    """Identifies the feature code + label settings a dataset row was built with."""
    reg = reg or default_registry()
    blob = json.dumps({"groups": [(g.name, g.version, g.columns, inspect.getsource(g.fn)) for g in reg.groups], "label": label_cfg or {}},
                      sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:10]
