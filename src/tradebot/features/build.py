"""Build point-in-time features + labels for every symbol into data/features/<version>/<snapshot>/.

Output is keyed by the clean-data snapshot hash and the feature version, so changed data or
changed features never silently reuse old files.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from pathlib import Path

import polars as pl

from tradebot.data.calendar import sessions
from tradebot.data.corporate import forward_adjust
from tradebot.data.schema import SPLIT_COLUMNS
from tradebot.data.store import current_snapshot_hash, read_clean_bars, read_optional, sha256_file, write_parquet_atomic
from tradebot.features.groups import default_registry, g_returns
from tradebot.features.labels import LABEL_COLS, add_labels
from tradebot.features.panel import to_panel
from tradebot.features.registry import Inputs, LeakageError, Registry, probe

log = logging.getLogger("tradebot.features")

META_COLS = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "close_ts", "filled",
             "open", "high", "low", "close", "volume"]


def session_range(clean_root) -> pl.DataFrame:
    """First..last session in the clean store, read lazily (only the `session` column)."""
    files = sorted((Path(clean_root) / "bars").glob("symbol=*/year=*/data.parquet"))
    if not files:
        raise FileNotFoundError(f"no clean bars under {clean_root}")
    b = pl.scan_parquet(files).select(pl.col("session").min().alias("a"), pl.col("session").max().alias("b")).collect()
    return sessions(b["a"][0], b["b"][0])


def load_symbol_panel(clean_root, sym: str, sess: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    bars = read_clean_bars(clean_root, [sym])
    if bars.is_empty():
        return bars
    p = to_panel(bars, sess)
    return forward_adjust(p, splits).drop("factor")


def market_context(clean_root, cfg, sess, splits) -> pl.DataFrame:
    """Per-minute ETF returns used by every symbol: SPY/QQQ and each sector ETF's 15-min return."""
    sectors = sorted({s for s in cfg.universe.stocks.values()})
    wanted = list(dict.fromkeys(["SPY", "QQQ", *sectors]))
    ctx = None
    for etf in wanted:
        p = load_symbol_panel(clean_root, etf, sess, splits)
        if p.is_empty():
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


def labeled_news(clean_root) -> pl.DataFrame:
    news_p, lab_p = Path(clean_root) / "news.parquet", Path(clean_root) / "news_labels.parquet"
    if not news_p.exists() or not lab_p.exists():
        return pl.DataFrame(schema={"symbol": pl.String, "available_at": pl.Datetime("us", "UTC"), "sentiment": pl.Float64, "relevance": pl.Float64})
    labels = pl.read_parquet(lab_p)
    # one label per headline: prefer the most recent prompt version of whichever model labeled it
    labels = labels.sort("prompt_version").unique(subset=["id", "symbol"], keep="last")
    news = pl.read_parquet(news_p).join(labels.select("id", "symbol", "sentiment", "relevance"), on=["id", "symbol"], how="inner")
    return news.select("symbol", "available_at", "sentiment", "relevance").sort("available_at")


def feature_version_hash(reg: Registry, cfg) -> str:
    import inspect

    blob = json.dumps(
        {"groups": [(g.name, g.version, g.columns, inspect.getsource(g.fn)) for g in reg.groups],
         "label": cfg.train.label.model_dump()},
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def features_dir(cfg) -> Path:
    snap = current_snapshot_hash(cfg.data.paths.clean)
    return Path(cfg.data.paths.features) / cfg.train.feature_version / snap


def build_inputs(cfg, sym, sess, splits, ctx, news) -> Inputs | None:
    clean = cfg.data.paths.clean
    p = load_symbol_panel(clean, sym, sess, splits)
    if p.is_empty():
        return None
    return Inputs(panel=p, market=ctx, news=news.filter(pl.col("symbol") == sym), sessions=sess, sector=cfg.universe.sector_of(sym))


def build_features(cfg, symbols: list[str] | None = None, probe_first: bool = True) -> dict:
    clean = cfg.data.paths.clean
    reg = default_registry()
    sess = session_range(clean)
    splits = read_optional(Path(clean) / "splits.parquet", SPLIT_COLUMNS)
    ctx = market_context(clean, cfg, sess, splits)
    news = labeled_news(clean)
    out_dir = features_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = symbols or [s for s in cfg.universe.symbols if any((Path(clean) / "bars" / f"symbol={s}").glob("*"))]
    lab = cfg.train.label
    meta = {"feature_columns": reg.columns, "label_columns": LABEL_COLS, "version": cfg.train.feature_version,
            "version_hash": feature_version_hash(reg, cfg), "snapshot": current_snapshot_hash(clean), "files": {}}
    for i, sym in enumerate(symbols):
        inp = build_inputs(cfg, sym, sess, splits, ctx, news)
        if inp is None:
            continue
        if probe_first and i == 0:
            small = _probe_slice(inp, sessions_n=12)
            bad = probe(reg, small, cuts=3)
            if bad:
                raise LeakageError(f"leakage probe failed before build: {bad[:5]}")
        df = reg.compute(inp)
        df = add_labels(df, lab.horizon_minutes, lab.cost_bps, lab.barrier_k)
        keep = META_COLS + reg.columns + LABEL_COLS
        df = df.select(keep).with_columns([pl.col(c).cast(pl.Float32) for c in reg.columns])
        path = out_dir / f"{sym}.parquet"
        meta["files"][sym] = write_parquet_atomic(df, path)
        log.info("features %s: %d rows", sym, df.height)
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=1))
    return {"dir": str(out_dir), "symbols": len(meta["files"]), "features": len(reg.columns), "version_hash": meta["version_hash"]}


def _probe_slice(inp: Inputs, sessions_n: int) -> Inputs:
    """A small but complete window (vol_z needs ~20 prior sessions; we take the latest N)."""
    ss = inp.panel["session"].unique().sort()
    keep = ss.tail(sessions_n)
    p = inp.panel.filter(pl.col("session").is_in(keep.implode()))
    lo, hi = p["ts"].min(), p["ts"].max()
    news = inp.news.filter((pl.col("available_at") >= lo - pl.duration(days=4)) & (pl.col("available_at") <= hi + pl.duration(days=1))) if inp.news.height else inp.news
    return Inputs(panel=p, market=inp.market.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi)), news=news,
                  sessions=inp.sessions.filter(pl.col("session").is_in(keep.implode())), sector=inp.sector)


def load_features(cfg, symbols: list[str] | None = None, start=None, end=None, columns: list[str] | None = None) -> pl.DataFrame:
    d = features_dir(cfg)
    files = sorted(d.glob("*.parquet"))
    if symbols is not None:
        files = [f for f in files if f.stem in set(symbols)]
    if not files:
        raise FileNotFoundError(f"no features in {d}; run `make features`")
    lf = pl.scan_parquet(files)
    if start is not None:
        lf = lf.filter(pl.col("session") >= start)
    if end is not None:
        lf = lf.filter(pl.col("session") < end)
    if columns is not None:
        lf = lf.select(columns)
    return lf.collect()


def verify_features(cfg) -> tuple[bool, list[str]]:
    d = features_dir(cfg)
    meta_p = d / "_meta.json"
    if not meta_p.exists():
        return False, ["no _meta.json"]
    meta = json.loads(meta_p.read_text())
    probs = [f"{s}: hash mismatch" for s, h in meta["files"].items() if not (d / f"{s}.parquet").exists() or sha256_file(d / f"{s}.parquet") != h]
    return not probs, probs


_ = date  # keep import for type hints in callers


def arrays_from_store(cfg, extra_cols: list[str] | None = None, start=None, end=None, symbols: list[str] | None = None):
    """Build simulator matrices one symbol at a time, so a full multi-year, 50-symbol backtest
    never holds the long-format frame in memory."""
    import numpy as np

    from tradebot.sim.engine import MarketArrays

    extra_cols = extra_cols or []
    d = features_dir(cfg)
    files = sorted(d.glob("*.parquet"))
    if symbols is not None:
        files = [f for f in files if f.stem in set(symbols)]
    lf = pl.scan_parquet(files)
    if start is not None:
        lf = lf.filter(pl.col("session") >= start)
    if end is not None:
        lf = lf.filter(pl.col("session") < end)
    times = lf.select("ts", "session", "minute_of_session", "session_minutes").unique(subset=["ts"]).collect().sort("ts")
    T, N = times.height, len(files)
    tix = times.select("ts").with_row_index("_ti")
    base = ["open", "high", "low", "close", "volume", "rv_60", "rv_15"]
    mats = {c: np.full((T, N), np.nan) for c in base + extra_cols}
    syms = []
    for j, f in enumerate(files):
        q = pl.scan_parquet(f)
        if start is not None:
            q = q.filter(pl.col("session") >= start)
        if end is not None:
            q = q.filter(pl.col("session") < end)
        part = q.select("ts", *[c for c in base + extra_cols]).collect().join(tix, on="ts", how="inner")
        ti = part["_ti"].to_numpy()
        for c in mats:
            mats[c][ti, j] = part[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        syms.append(f.stem)
    _, session_id = np.unique(times["session"].to_numpy(), return_inverse=True)
    sigma = np.where(np.isnan(mats["rv_60"]), mats["rv_15"], mats["rv_60"])
    return MarketArrays(
        symbols=syms, ts=times["ts"].to_numpy(), session_id=session_id.astype(int),
        minutes_to_close=(times["session_minutes"] - times["minute_of_session"] - 1).to_numpy().astype(int),
        open=mats["open"], high=mats["high"], low=mats["low"], close=mats["close"],
        volume=np.nan_to_num(mats["volume"], nan=0.0), sigma=sigma,
        is_etf=np.array([bool(cfg.universe.is_etf(s)) for s in syms]), extra={c: mats[c] for c in extra_cols},
        session_dates=times["session"].to_numpy(),
    )
