"""Niche 1: end-of-day market intraday momentum in index and sector ETFs.

Published pattern: the market's return from the previous close to ~15:30 predicts the return
over the last half hour (Gao, Han, Li & Zhou 2018; Baltussen, Da, Lammers & Martens 2021),
plausibly because option market makers and leveraged ETFs must hedge in the direction of
the day's move into the close.

Timing (k = decision_bars_before_close, default 31):
  decision  = close of the bar with k-1 minutes left after it (15:29 bar -> 15:30 on full days)
  entry     = open of the next bar (15:30), through the normal fill path (cap, slippage, fees)
  exit      = closing price of the session's last bar (market-on-close)
One decision per ETF per day. Half days use the same offsets from their earlier close.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from tradebot.config import SimCfg
from tradebot.features.build import arrays_from_store, features_dir, load_features
from tradebot.sim.engine import Simulator
from tradebot.sim.strategies import HoldingSignal
from tradebot.train.metrics import deflated_sharpe, summarize
from tradebot.train.splits import make_folds

EOD_FEATURES = ["r_day", "r_fh", "r_mid", "r_slh", "rv_day", "vol_ratio", "gap", "spy_r_day", "spy_rv_day",
                "prev_last30", "dow", "is_half_day"]
MINUTE_COLS = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "open", "close", "volume", "gap"]


def eod_rows(minutes: pl.DataFrame, k: int = 31) -> pl.DataFrame:
    """One row per (symbol, session): features known at the decision bar + the last-half-hour label.

    `minutes` = minute rows from the feature store (raw open/close are fine for intraday ratios;
    `gap` is split-adjusted). Sessions whose decision bar is missing produce no row.
    """
    dec = k - 1  # minutes_to_close of the decision bar
    df = minutes.sort("symbol", "ts").with_columns(
        (pl.col("session_minutes") - pl.col("minute_of_session") - 1).alias("mtc")
    )
    known = df.filter(pl.col("mtc") >= dec).with_columns(
        (pl.col("close") / pl.col("close").shift(1)).log().over("symbol", "session").alias("_lr")
    )
    feats = known.group_by("symbol", "session").agg(
        pl.col("mtc").min().alias("_last_mtc"),
        pl.col("ts").max().alias("decision_ts"),
        pl.col("open").first().alias("_first_open"),
        pl.col("close").last().alias("_dec_close"),
        pl.col("close").filter(pl.col("minute_of_session") == 29).first().alias("_fh_close"),
        pl.col("close").filter(pl.col("mtc") == dec + 30).first().alias("_slh_close"),
        pl.col("_lr").std().alias("rv_day"),
        pl.col("volume").sum().alias("_vol"),
        pl.col("gap").first().cast(pl.Float64).alias("gap"),
        pl.col("session_minutes").first().alias("_n"),
    ).filter(pl.col("_last_mtc") == dec)
    feats = feats.with_columns(
        (pl.col("gap").fill_null(0.0) + (pl.col("_dec_close") / pl.col("_first_open")).log()).alias("r_day"),
        (pl.col("gap").fill_null(0.0) + (pl.col("_fh_close") / pl.col("_first_open")).log()).alias("r_fh"),
        (pl.col("_dec_close") / pl.col("_slh_close")).log().alias("r_slh"),
    ).with_columns((pl.col("r_day") - pl.col("r_fh") - pl.col("r_slh")).alias("r_mid"))
    labels = df.filter(pl.col("mtc") <= dec - 1).group_by("symbol", "session").agg(
        pl.col("open").filter(pl.col("mtc") == dec - 1).first().alias("_entry_open"),
        pl.col("close").filter(pl.col("mtc") == 0).first().alias("_last_close"),
    ).with_columns((pl.col("_last_close") / pl.col("_entry_open")).log().alias("y"))
    out = feats.join(labels.select("symbol", "session", "y"), on=["symbol", "session"], how="left").sort("symbol", "session")
    out = out.with_columns(
        (pl.col("_vol") / pl.col("_vol").rolling_mean(20, min_samples=5).shift(1).over("symbol")).alias("vol_ratio"),
        pl.col("y").shift(1).over("symbol").alias("prev_last30"),
        pl.col("session").dt.weekday().cast(pl.Float64).alias("dow"),
        (pl.col("_n") < 390).cast(pl.Float64).alias("is_half_day"),
    )
    spy = out.filter(pl.col("symbol") == "SPY").select("session", pl.col("r_day").alias("spy_r_day"), pl.col("rv_day").alias("spy_rv_day"))
    out = out.join(spy, on="session", how="left") if spy.height else out.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("spy_r_day"), pl.lit(None, dtype=pl.Float64).alias("spy_rv_day"))
    return out.select("symbol", "session", "decision_ts", *EOD_FEATURES, "y").sort("session", "symbol")


def eod_dataset(cfg, symbols: list[str] | None = None) -> pl.DataFrame:
    have = {p.stem for p in features_dir(cfg).glob("*.parquet")}
    syms = [s for s in (symbols or cfg.train.eod.symbols) if s in have]
    if not syms:
        raise RuntimeError("none of the EOD symbols are in the feature store; run `make features`")
    parts = [eod_rows(load_features(cfg, [s], columns=MINUTE_COLS), cfg.train.eod.decision_bars_before_close) for s in syms]
    rows = pl.concat(parts)
    # SPY context must be joined across symbols: recompute from the SPY rows
    spy = rows.filter(pl.col("symbol") == "SPY").select("session", pl.col("r_day").alias("_sr"), pl.col("rv_day").alias("_sv"))
    if spy.height:
        rows = rows.drop("spy_r_day", "spy_rv_day").join(spy, on="session", how="left").rename({"_sr": "spy_r_day", "_sv": "spy_rv_day"})
    return rows.select("symbol", "session", "decision_ts", *EOD_FEATURES, "y").sort("session", "symbol")


# ---------------------------------------------------------------- policies
def _fit(cfg, tr: pl.DataFrame, va: pl.DataFrame, seed: int):
    params = dict(cfg.train.eod.lgbm)
    rounds = int(params.pop("num_boost_round", 300))
    es = int(params.pop("early_stopping_rounds", 30))
    params.update(seed=seed, deterministic=True, force_row_wise=True)
    params.setdefault("num_threads", 2)
    tr, va = tr.filter(pl.col("y").is_not_null()), va.filter(pl.col("y").is_not_null())
    dtr = lgb.Dataset(tr.select(EOD_FEATURES).to_numpy(), tr["y"].to_numpy(), feature_name=EOD_FEATURES)
    dva = lgb.Dataset(va.select(EOD_FEATURES).to_numpy(), va["y"].to_numpy(), reference=dtr)
    return lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])


def policies(rows: pl.DataFrame, pred: np.ndarray | None, edge_bps: float, seed: int, n_random: int) -> dict[str, tuple[np.ndarray, bool]]:
    """name -> (direction per row in {-1, 0, +1}, needs_short)."""
    r = np.nan_to_num(rows["r_day"].to_numpy())
    out: dict[str, tuple[np.ndarray, bool]] = {
        "rule_long_short": (np.sign(r), True),
        "rule_long_only": ((r > 0).astype(float), False),
        "always_long": (np.ones(len(r)), False),
        "never_trade": (np.zeros(len(r)), False),
    }
    if pred is not None:
        e = pred * 1e4
        out["model_long_short"] = (np.where(np.abs(e) > edge_bps, np.sign(e), 0.0), True)
        out["model_long_only"] = (np.where(e > edge_bps, 1.0, 0.0), False)
    for s in range(n_random):
        rng = np.random.default_rng(seed * 100 + s)
        out[f"random_{s}"] = (np.where(rng.random(len(r)) < 0.5, -1.0, 1.0), True)
    return out


def _sim_cfg(cfg, allow_short: bool) -> SimCfg:
    sc = SimCfg(**cfg.sim.model_dump())
    sc.allow_short = allow_short
    sc.risk.flatten_minutes_before_close = 0  # exit is the market-on-close at the last bar
    # headroom over the target size so 30 minutes of price drift does not trigger cap trims
    sc.risk.max_position_frac = max(sc.risk.max_position_frac, cfg.train.eod.position_frac * 1.25)
    return sc


def simulate(cfg, m, rows: pl.DataFrame, direction: np.ndarray, allow_short: bool):
    """Place each row's direction at its decision bar and run the minute simulator."""
    k = cfg.train.eod.decision_bars_before_close
    dec_t = np.nonzero(m.minutes_to_close == k - 1)[0]
    t_of_session = {d: int(t) for d, t in zip(m.session_dates[dec_t], dec_t)}
    j_of = {s: j for j, s in enumerate(m.symbols)}
    entry = np.zeros((m.T, m.N), dtype=bool)
    dmat = np.zeros((m.T, m.N))
    for (sess, sym, d) in zip(rows["session"].to_numpy(), rows["symbol"].to_list(), direction):
        t, j = t_of_session.get(sess), j_of.get(sym)
        if t is None or j is None or d == 0:
            continue
        entry[t, j], dmat[t, j] = True, d
    # hold through the bar before the last one (k-1 bars); the engine then exits at the last bar's close.
    # A longer hold would spill into the next session and re-enter at its open.
    res = Simulator(_sim_cfg(cfg, allow_short), m).run(HoldingSignal(entry, k - 1, cfg.train.eod.position_frac, dmat), check_every=25)
    return res


def execution_audit(cfg, m, res) -> dict:
    """What must never happen: a fill before the 15:30 open, a position cut before the close, an exit
    anywhere but the last bar's close, or a position held overnight. Entries may land a bar or two
    late when the 15:30 bar has no volume (or the participation cap binds); those are counted."""
    k = cfg.train.eod.decision_bars_before_close
    f = res.fills.sort("i", "t_fill")
    if f.height == 0:
        return {"ok": res.stats["overnight_positions"] == 0, "fills": 0, "entries": 0, "exits": 0, "delayed_entries": 0}
    f = f.with_columns(pl.Series("mtc", m.minutes_to_close[f["t_fill"].to_numpy()]))
    f = f.with_columns(pl.col("qty").cum_sum().over("i").alias("_after")).with_columns((pl.col("_after") - pl.col("qty")).alias("_before"))
    regular = f.filter(~pl.col("forced"))
    early = regular.filter(pl.col("mtc") > k - 2).height
    cuts = regular.filter(pl.col("_after").abs() < pl.col("_before").abs() - 1e-9).height
    bad_exit = f.filter(pl.col("forced") & (pl.col("mtc") != 0)).height
    entries = regular.filter((pl.col("_before").abs() < 1e-9)).height
    delayed = regular.filter(pl.col("mtc") < k - 2).height
    exits = f.filter(pl.col("forced")).height
    ok = early == 0 and cuts == 0 and bad_exit == 0 and res.stats["overnight_positions"] == 0 and exits == entries
    return {"ok": ok, "fills": f.height, "entries": entries, "exits": exits, "delayed_entries": delayed,
            "fills_before_1530": early, "cuts_before_close": cuts, "exits_off_close": bad_exit, "overnight": res.stats["overnight_positions"]}


def truncation_probe(cfg, n_cuts: int = 40, seed: int = 0, symbols: list[str] | None = None) -> list[str]:
    """Recompute EOD rows on minutes cut at a session's decision time; that session's features must not change."""
    have = {p.stem for p in features_dir(cfg).glob("*.parquet")}
    syms = [s for s in (symbols or ["SPY", "QQQ", "IWM"]) if s in have][:2] or sorted(have)[:1]
    mins = pl.concat([load_features(cfg, [s], columns=MINUTE_COLS) for s in syms])
    ss = mins["session"].unique().sort().to_list()
    window = ss[-80:]
    mins = mins.filter(pl.col("session").is_in(window))
    k = cfg.train.eod.decision_bars_before_close
    full = eod_rows(mins, k)
    rng = np.random.default_rng(seed)
    bad = []
    for sess in rng.choice(window[25:], size=min(n_cuts, len(window) - 25), replace=False):
        ref = full.filter(pl.col("session") == sess)
        if ref.is_empty():
            continue
        T = ref["decision_ts"].max()
        part = eod_rows(mins.filter(pl.col("ts") <= T), k).filter(pl.col("session") == sess)
        for c in EOD_FEATURES:
            a = ref.sort("symbol")[c].to_numpy().astype(float)
            b = part.sort("symbol")[c].to_numpy().astype(float)
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=1e-15, equal_nan=True):
                bad.append(f"{c}@{sess}")
    return bad


def _auc(y, p) -> float:
    ok = np.isfinite(y) & np.isfinite(p) & (y != 0)
    if ok.sum() < 30 or len(np.unique(y[ok] > 0)) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok] > 0, p[ok]))


def decay_table(rows: pl.DataFrame, cost_bps: float) -> pl.DataFrame:
    """Per-year edge of the published rule, from labels alone (no simulator): has it decayed?"""
    r = rows.filter(pl.col("y").is_not_null() & pl.col("r_day").is_not_null())
    return (
        r.with_columns((pl.col("r_day").sign() * pl.col("y") * 1e4).alias("rule_bps"), pl.col("session").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.len().alias("trades"),
            pl.col("rule_bps").mean().alias("gross_bps_per_trade"),
            (pl.col("rule_bps").mean() - cost_bps).alias("net_bps_per_trade"),
            (pl.col("rule_bps") > 0).mean().alias("hit_rate"),
            pl.corr("r_day", "y").alias("corr_rday_last30"),
        )
        .sort("year")
    )


def run_eod(cfg, max_folds: int | None = None, track: bool = True, symbols: list[str] | None = None) -> dict:
    t0 = time.time()
    ec = cfg.train.eod
    rows = eod_dataset(cfg, symbols)
    sessions = rows["session"].unique().sort().to_list()
    folds, vault = make_folds(sessions, cfg.train.splits)
    if max_folds:
        folds = folds[-max_folds:]
    if not folds:
        raise RuntimeError("not enough history for one walk-forward fold")
    agg: dict[str, dict] = {}
    daily: dict[str, list] = {}
    fold_out, aucs, ics = [], [], []
    for f in folds:
        def rng(a, b):
            return rows.filter((pl.col("session") >= a) & (pl.col("session") < b))

        tr, va, te = rng(*f.train), rng(*f.val), rng(*f.test)
        model = _fit(cfg, tr, va, cfg.train.seed)
        pred = model.predict(te.select(EOD_FEATURES).to_numpy(), num_iteration=model.best_iteration)
        y = te["y"].to_numpy().astype(float)
        aucs.append(_auc(y, pred))
        ok = np.isfinite(y) & np.isfinite(pred)
        ics.append(float(spearmanr(pred[ok], y[ok]).statistic) if ok.sum() > 30 and np.std(pred[ok]) > 0 else float("nan"))
        m = arrays_from_store(cfg, [], start=f.test[0], end=f.test[1], symbols=sorted(rows["symbol"].unique().to_list()))
        fr = {}
        for name, (d, short) in policies(te, pred, ec.entry_edge_bps, cfg.train.seed + f.k, ec.random_seeds).items():
            res = simulate(cfg, m, te, d, short)
            s = summarize(res, cfg.sim.initial_cash)
            key = "random" if name.startswith("random_") else name
            fr.setdefault(key, []).append(s)
            se, s0 = res.session_equity, res.session_start_equity[: len(res.session_equity)]
            if not name.startswith("random_"):
                daily.setdefault(key, []).append(se / s0 - 1.0)
        for key, lst in fr.items():
            a = agg.setdefault(key, {"net_pnl": 0.0, "gross_pnl": 0.0, "costs": 0.0, "trades": 0})
            n = len(lst)
            for fld in ("net_pnl", "gross_pnl", "costs"):
                a[fld] += sum(x[fld] for x in lst) / n
            a["trades"] += int(round(sum(x["trades"] for x in lst) / n))
        fold_out.append({"k": f.k, "test": [str(f.test[0]), str(f.test[1])], "auc": aucs[-1], "ic": ics[-1], "best_iter": int(model.best_iteration or 0),
                         "net_pnl": {k: round(sum(x["net_pnl"] for x in v) / len(v), 2) for k, v in fr.items()}})
    for key, parts in daily.items():
        dr = np.concatenate(parts)
        sd = float(np.std(dr, ddof=1)) if len(dr) > 1 else 0.0
        agg[key]["sharpe"] = float(np.mean(dr) / sd * math.sqrt(252)) if sd > 0 else 0.0
        agg[key]["daily_sr"] = float(np.mean(dr) / sd) if sd > 0 else 0.0
        agg[key]["sessions"] = int(len(dr))
        agg[key]["max_drawdown_pct"] = float(_mdd(dr) * 100)
    dev = rows.filter(pl.col("session") < vault)
    decay = decay_table(dev, ec.cost_bps)
    best = agg.get("model_long_short", {})
    n_trials = _ledger_trials(cfg) + 1
    summary = {
        "niche": "eod_market_intraday_momentum",
        "symbols": sorted(rows["symbol"].unique().to_list()),
        "rows": rows.height,
        "folds": len(folds),
        "vault_start": str(vault),
        "auc_mean": _nanmean(aucs),
        "ic_mean": _nanmean(ics),
        "policies": agg,
        "decay_by_year": decay.to_dicts(),
        "model_beats_rule_and_baselines": bool(best) and all(
            best["net_pnl"] > agg[k]["net_pnl"] for k in ("rule_long_short", "always_long", "never_trade", "random")),
        "deflated_sharpe_model_ls": deflated_sharpe(best.get("daily_sr", 0.0), best.get("sessions", 0), n_trials, None) if best else None,
        "n_trials": n_trials,
        "folds_detail": fold_out,
        "provenance": {"config": cfg.fingerprint(), "features": str(features_dir(cfg)), "seconds": round(time.time() - t0, 1),
                       "at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    if track:
        _write(cfg, summary, decay)
    return summary


def _nanmean(x) -> float:
    a = np.asarray(x, dtype=float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else float("nan")


def _mdd(daily: np.ndarray) -> float:
    eq = np.cumprod(1 + daily)
    peak = np.maximum.accumulate(eq)
    return float(np.max((peak - eq) / peak)) if len(eq) else 0.0


def _ledger_trials(cfg) -> int:
    p = Path(cfg.train.tracking.trials_ledger)
    if not p.exists():
        return 0
    return sum(1 for ln in p.read_text().splitlines() if '"niche": "eod' in ln)


def _write(cfg, s: dict, decay: pl.DataFrame) -> None:
    runs = Path(cfg.train.tracking.trials_ledger).parent
    runs.mkdir(parents=True, exist_ok=True)
    stamp = s["provenance"]["at"].replace(":", "").replace("-", "")
    (runs / f"eod_{stamp}.json").write_text(json.dumps(s, indent=1, default=str))
    with open(cfg.train.tracking.trials_ledger, "a") as fh:
        fh.write(json.dumps({"niche": "eod", "at": s["provenance"]["at"], "config": s["provenance"]["config"],
                             "daily_sr": s["policies"].get("model_long_short", {}).get("daily_sr", 0.0)}) + "\n")
    order = ["model_long_short", "model_long_only", "rule_long_short", "rule_long_only", "always_long", "random", "never_trade"]
    lines = [
        "# End-of-day ETF momentum: walk-forward report",
        "",
        f"- Generated {s['provenance']['at']}; {s['folds']} test folds of 3 months; vault (untouched) starts {s['vault_start']}",
        f"- ETFs: {', '.join(s['symbols'])}; {s['rows']} symbol-days",
        f"- Model out of sample: AUC {s['auc_mean']:.4f}, IC {s['ic_mean']:.4f}; beats rule and baselines after costs: **{s['model_beats_rule_and_baselines']}**",
        f"- Deflated Sharpe (model long/short, {s['n_trials']} EOD trials so far): {s['deflated_sharpe_model_ls']}",
        "",
        "## Policies, simulated with costs (all test folds)",
        "",
        "| Policy | Net PnL ($) | Gross PnL ($) | Costs ($) | Trades | Sharpe | Max DD (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in order:
        if k in s["policies"]:
            p = s["policies"][k]
            lines.append(f"| {k} | {p['net_pnl']:,.0f} | {p['gross_pnl']:,.0f} | {p['costs']:,.0f} | {p['trades']:,} | "
                         f"{p.get('sharpe', float('nan')):.2f} | {p.get('max_drawdown_pct', float('nan')):.1f} |")
    lines += ["", "Random = mean of random-direction seeds (expected gross = 0). Long/short policies need a margin account.", "",
              "## Has the published rule decayed? (development period only, from labels)", "",
              "| Year | Trades | Gross bps/trade | Net bps/trade | Hit rate | corr(r_day, last 30m) |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in decay.iter_rows(named=True):
        lines.append(f"| {r['year']} | {r['trades']} | {r['gross_bps_per_trade']:.2f} | {r['net_bps_per_trade']:.2f} | {r['hit_rate']:.3f} | {r['corr_rday_last30']:.3f} |")
    (runs / "eod_report.md").write_text("\n".join(lines) + "\n")
