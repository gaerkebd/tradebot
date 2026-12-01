"""Walk-forward training: LightGBM per fold, scored INSIDE the simulator against baselines.

Per fold: train (stride-sampled rows) -> early-stop on validation -> predict every test minute
-> simulate the policy with costs -> simulate baselines on the same window -> log everything.
A model only counts if it beats never-trade, random entries and momentum after costs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from tradebot.data.store import current_snapshot_hash
from tradebot.features.build import features_dir, load_features
from tradebot.features.groups import default_registry
from tradebot.sim.engine import Simulator, arrays_from_frame
from tradebot.sim.strategies import HoldingSignal, NeverTrade, random_entries
from tradebot.train.metrics import deflated_sharpe, summarize
from tradebot.train.splits import Fold, make_folds

log = logging.getLogger("tradebot.train")
FEATURES = default_registry().columns


def _git_commit() -> str:
    try:
        import subprocess

        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "nogit"


def all_sessions(cfg) -> list:
    d = features_dir(cfg)
    lf = pl.scan_parquet(sorted(d.glob("*.parquet")))
    return lf.select(pl.col("session").unique()).collect()["session"].sort().to_list()


def _load(cfg, rng: tuple, stride: int | None, label: str, symbols=None) -> pl.DataFrame:
    cols = ["symbol", "ts", "session", "minute_of_session", "session_minutes", "close_ts", "open", "high", "low", "close", "volume",
            *FEATURES, "fwd_ret", "y_net", "y_tb", "label_end"]
    df = load_features(cfg, symbols=symbols, start=rng[0], end=rng[1], columns=list(dict.fromkeys(cols)))
    if stride:
        df = df.filter((pl.col("minute_of_session") % stride) == 0)
    return df


def fit_model(cfg, tr: pl.DataFrame, va: pl.DataFrame, label: str, seed: int, shuffle_labels: bool):
    tr = tr.filter(pl.col(label).is_not_null())
    va = va.filter(pl.col(label).is_not_null())
    Xtr, Xva = tr.select(FEATURES).to_numpy().astype(np.float32), va.select(FEATURES).to_numpy().astype(np.float32)
    ytr, yva = tr[label].to_numpy().astype(np.float64), va[label].to_numpy().astype(np.float64)
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        ytr, yva = rng.permutation(ytr), rng.permutation(yva)
    params = dict(cfg.train.lgbm)
    rounds = int(params.pop("num_boost_round", 400))
    es = int(params.pop("early_stopping_rounds", 30))
    params.update(seed=seed, deterministic=True, force_row_wise=True)
    params.setdefault("num_threads", 2)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=FEATURES, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    booster = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
    return booster


def policy(cfg, m, pred: np.ndarray, ref_sigma: float):
    p = cfg.train.policy
    edge = pred * 1e4
    if cfg.sim.allow_short:
        entry = np.abs(edge) > p.entry_edge_bps
        direction = np.sign(edge)
    else:
        entry = edge > p.entry_edge_bps
        direction = np.ones_like(edge)
    entry &= np.isfinite(pred)
    size = sizing(cfg, m.sigma, ref_sigma)
    return entry, direction, size


def sizing(cfg, sigma: np.ndarray, ref_sigma: float) -> np.ndarray:
    s = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    size = cfg.train.policy.target_vol_frac * ref_sigma / s
    return np.clip(np.nan_to_num(size, nan=0.0), 0.0, cfg.sim.risk.max_position_frac)


def run_window(cfg, m, entry, direction, size, hold) -> dict:
    res = Simulator(cfg.sim, m).run(HoldingSignal(entry, hold, size, direction))
    return {"res": res, "metrics": summarize(res, cfg.sim.initial_cash)}


def _auc(y, p) -> float:
    ok = np.isfinite(y) & np.isfinite(p) & (y != 0)
    if ok.sum() < 50 or len(np.unique(y[ok] > 0)) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok] > 0, p[ok]))


@dataclass
class FoldResult:
    fold: Fold
    model: dict
    baselines: dict
    auc: float
    ic: float
    best_iter: int
    daily_returns: np.ndarray


def run_fold(cfg, fold: Fold, label: str, seed: int, shuffle_labels: bool, symbols=None, baselines: bool = True) -> FoldResult:
    stride = cfg.train.sample_stride_minutes
    tr = _load(cfg, fold.train, stride, label, symbols)
    va = _load(cfg, fold.val, stride, label, symbols)
    booster = fit_model(cfg, tr, va, label, seed, shuffle_labels)
    ref_sigma = float(np.nanmedian(tr["rv_60"].to_numpy()))
    del tr, va
    te = _load(cfg, fold.test, None, label, symbols)
    te = te.with_columns(pl.Series("pred", booster.predict(te.select(FEATURES).to_numpy().astype(np.float32), num_iteration=booster.best_iteration)))
    y = te["fwd_ret"].to_numpy().astype(float)
    pr = te["pred"].to_numpy().astype(float)
    auc = _auc(y, pr)
    ok = np.isfinite(y) & np.isfinite(pr)
    ic = float(spearmanr(pr[ok], y[ok]).statistic) if ok.sum() > 50 else float("nan")
    m = arrays_from_frame(te, cfg.universe.is_etf, ["pred", "ret_15"])
    hold = cfg.train.policy.hold_minutes
    entry, direction, size = policy(cfg, m, m.extra["pred"], ref_sigma)
    model = run_window(cfg, m, entry, direction, size, hold)
    base = {}
    if baselines:
        base["never_trade"] = summarize(Simulator(cfg.sim, m).run(NeverTrade()), cfg.sim.initial_cash)
        tradable = np.isfinite(m.close)
        # match the model's number of round trips: entries arrive at rate p while flat
        n_trips = max(model["metrics"]["trades"], 1)
        rate = float(min(1.0, n_trips / max(tradable.sum() - n_trips * hold, 1)))
        rnd = []
        for s in range(cfg.train.baselines.random_seeds):
            e = random_entries(m.T, m.N, rate, seed * 1000 + s, tradable)
            d = np.where(np.random.default_rng(seed * 1000 + s + 7).random((m.T, m.N)) < 0.5, -1.0, 1.0) if cfg.sim.allow_short else 1.0
            rnd.append(run_window(cfg, m, e, d, size, hold)["metrics"])
        base["random"] = {k: float(np.mean([r[k] for r in rnd])) for k in ("net_pnl", "gross_pnl", "costs", "sharpe", "trades")}
        mom = np.nan_to_num(m.extra["ret_15"]) > cfg.train.baselines.momentum_threshold
        base["momentum"] = run_window(cfg, m, mom, 1.0, size, hold)["metrics"]
    se, s0 = model["res"].session_equity, model["res"].session_start_equity[: len(model["res"].session_equity)]
    return FoldResult(fold, model["metrics"], base, auc, ic, int(booster.best_iteration or 0), se / s0 - 1.0)


def metrics_hash(d: dict) -> str:
    def rnd(x):
        if isinstance(x, float):
            return None if math.isnan(x) else round(x, 6)
        if isinstance(x, dict):
            return {k: rnd(v) for k, v in sorted(x.items())}
        if isinstance(x, list):
            return [rnd(v) for v in x]
        return x

    return hashlib.sha256(json.dumps(rnd(d), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _ledger(cfg) -> list[dict]:
    p = Path(cfg.train.tracking.trials_ledger)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def walk_forward(cfg, label: str = "y_net", shuffle_labels: bool = False, symbols=None, baselines: bool = True,
                 record_trial: bool = True, max_folds: int | None = None, note: str = "", track: bool = True) -> dict:
    t0 = time.time()
    seed = cfg.train.seed
    folds, vault_start = make_folds(all_sessions(cfg), cfg.train.splits)
    if max_folds:
        folds = folds[-max_folds:]
    if not folds:
        raise RuntimeError("not enough history for one walk-forward fold; check splits config")
    results = [run_fold(cfg, f, label, seed, shuffle_labels, symbols, baselines) for f in folds]
    daily = np.concatenate([r.daily_returns for r in results])
    sd = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    daily_sr = float(np.mean(daily) / sd) if sd > 0 else 0.0
    ledger = _ledger(cfg)
    trial_srs = [t["daily_sr"] for t in ledger if not t.get("shuffle_labels")] + [daily_sr]
    n_trials = len(trial_srs)
    var = float(np.var(trial_srs, ddof=1)) if n_trials > 2 else None
    from scipy import stats as st

    summary = {
        "label": label,
        "shuffle_labels": shuffle_labels,
        "folds": len(results),
        "vault_start": str(vault_start),
        "sessions": int(len(daily)),
        "sharpe": daily_sr * math.sqrt(252),
        "daily_sr": daily_sr,
        "net_pnl": float(sum(r.model["net_pnl"] for r in results)),
        "gross_pnl": float(sum(r.model["gross_pnl"] for r in results)),
        "costs": float(sum(r.model["costs"] for r in results)),
        "trades": int(sum(r.model["trades"] for r in results)),
        "max_drawdown_pct": float(max(r.model["max_drawdown_pct"] for r in results)),
        "auc_mean": float(np.nanmean([r.auc for r in results])),
        "ic_mean": float(np.nanmean([r.ic for r in results])),
        "n_trials": n_trials,
        "deflated_sharpe": deflated_sharpe(daily_sr, len(daily), n_trials, var,
                                           float(st.skew(daily)) if len(daily) > 2 else 0.0,
                                           float(st.kurtosis(daily, fisher=False)) if len(daily) > 3 else 3.0),
        "survivorship_bias": "single stocks are today's large caps; results on them are optimistic",
    }
    if baselines:
        def tot(name, key="net_pnl"):
            return float(sum(r.baselines[name][key] for r in results))

        summary["baselines"] = {n: {"net_pnl": tot(n), "gross_pnl": tot(n, "gross_pnl")} for n in ("never_trade", "random", "momentum")}
        summary["beats_baselines"] = all(summary["net_pnl"] > summary["baselines"][n]["net_pnl"] for n in summary["baselines"])
    summary["folds_detail"] = [
        {"k": r.fold.k, "train": [str(x) for x in r.fold.train], "val": [str(x) for x in r.fold.val], "test": [str(x) for x in r.fold.test],
         "auc": r.auc, "ic": r.ic, "best_iter": r.best_iter, "model": r.model, "baselines": r.baselines}
        for r in results
    ]
    summary["metrics_hash"] = metrics_hash({k: v for k, v in summary.items() if k not in ("n_trials", "deflated_sharpe")})
    summary["provenance"] = {"config": cfg.fingerprint(), "snapshot": current_snapshot_hash(cfg.data.paths.clean), "git": _git_commit(),
                             "seed": seed, "features": str(features_dir(cfg)), "note": note,
                             "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1)}
    if record_trial and not shuffle_labels:
        p = Path(cfg.train.tracking.trials_ledger)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(json.dumps({"at": summary["provenance"]["at"], "config": summary["provenance"]["config"], "label": label,
                                 "daily_sr": daily_sr, "sessions": len(daily), "note": note, "shuffle_labels": False}) + "\n")
    if track:
        _track(cfg, summary)
    return summary


def _track(cfg, summary: dict) -> None:
    runs = Path(cfg.train.tracking.mlflow_uri).parent
    runs.mkdir(parents=True, exist_ok=True)
    stamp = summary["provenance"]["at"].replace(":", "").replace("-", "")
    (runs / f"walkforward_{stamp}_{summary['label']}{'_shuffled' if summary['shuffle_labels'] else ''}.json").write_text(json.dumps(summary, indent=1, default=str))
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        mlflow.set_tracking_uri(Path(cfg.train.tracking.mlflow_uri).resolve().as_uri())
        mlflow.set_experiment("walk_forward")
        with mlflow.start_run(run_name=f"{summary['label']}{'-shuffled' if summary['shuffle_labels'] else ''}"):
            mlflow.log_params({"label": summary["label"], "shuffle_labels": summary["shuffle_labels"], **summary["provenance"]})
            mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))})
            for fd in summary["folds_detail"]:
                mlflow.log_metrics({f"fold{fd['k']}_{k}": float(v) for k, v in fd["model"].items() if isinstance(v, (int, float)) and math.isfinite(float(v))})
    except Exception as e:  # tracking must never break a run
        log.warning("mlflow logging skipped: %s", e)
