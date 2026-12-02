"""Train a candidate model on the paper trader's own data, with a chronological holdout.

Layout in time (sessions):  [ train ... ][embargo][ validation ][embargo][ holdout ]
The validation slice early-stops LightGBM; the holdout is touched once and scores the model against
simple baselines. A model that beats them is only a *candidate*: its real test is its paper track record.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from tradebot.features.groups import default_registry
from tradebot.paper.finalize import current_version_hash, label_cfg
from tradebot.paper.journal import Journal, _git_commit
from tradebot.pipeline.dataset import load_dataset, usable_sessions
from tradebot.pipeline.registry import register_model

log = logging.getLogger("tradebot.train")


def split_sessions(sessions: list, valid: int, embargo: int) -> tuple[list, list, list]:
    test = sessions[-valid:]
    val_end = len(sessions) - valid - embargo
    val = sessions[val_end - valid : val_end]
    train = sessions[: val_end - valid - embargo]
    return train, val, test


def _clean(df: pl.DataFrame, feats: list[str]) -> pl.DataFrame:
    return df.filter(pl.col("y_net").is_not_null() & pl.col("y_net").is_finite()).filter(~pl.all_horizontal([pl.col(c).is_null() for c in feats]))


def evaluate(pred: np.ndarray, df: pl.DataFrame, edge_bps: float) -> dict:
    y = df["y_net"].to_numpy().astype(float)
    mom = df["ret_15"].fill_null(0.0).to_numpy() > 0.002
    take = pred > edge_bps / 1e4
    ic = float(spearmanr(pred, y).statistic) if len(y) > 10 and np.std(pred) > 0 else float("nan")
    by_day = df.with_columns(pl.Series("_p", pred)).group_by("session").agg(pl.corr("_p", "y_net", method="spearman").alias("ic"))
    m = {
        "rows": int(len(y)), "ic": ic, "ic_daily_mean": float(by_day["ic"].drop_nulls().mean()) if by_day.height else float("nan"),
        "hit_rate": float(np.mean(np.sign(pred) == np.sign(y))), "trades": int(take.sum()),
        "policy_net_bps": float(1e4 * y[take].mean()) if take.any() else float("nan"),
        "all_rows_net_bps": float(1e4 * y.mean()), "momentum_net_bps": float(1e4 * y[mom].mean()) if mom.any() else float("nan"),
    }
    base = max(m["all_rows_net_bps"], 0.0 if np.isnan(m["momentum_net_bps"]) else m["momentum_net_bps"])
    m["beats_baselines"] = bool(m["trades"] >= 100 and m["policy_net_bps"] > 0 and m["policy_net_bps"] > base)
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in m.items()}


def train_model(cfg, j: Journal, job_id: int) -> dict:
    pc = cfg.paper.pipeline
    feats = default_registry().columns
    sessions = usable_sessions(cfg)
    if len(sessions) < pc.min_sessions:
        raise RuntimeError(f"need {pc.min_sessions} usable sessions, have {len(sessions)}")
    tr_s, va_s, te_s = split_sessions(sessions, pc.valid_sessions, pc.embargo_sessions)
    if len(tr_s) < 5:
        raise RuntimeError(f"only {len(tr_s)} training sessions after holdout and embargo")
    cols = list(dict.fromkeys(["symbol", "ts", "session", "minute_of_session", "ret_15", "y_net", *feats]))
    tr, va, te = (_clean(load_dataset(cfg, s, pc.sample_stride_minutes, cols), feats) for s in (tr_s, va_s, te_s))
    if min(tr.height, va.height, te.height) < 50:
        raise RuntimeError(f"too few labeled rows: train={tr.height} val={va.height} test={te.height}")
    params = dict(pc.lgbm)
    params.setdefault("seed", pc.seed)
    rounds = int(params.pop("num_boost_round", 300))
    early = int(params.pop("early_stopping_rounds", 30))
    dtr = lgb.Dataset(tr.select(feats).to_numpy().astype(float), tr["y_net"].to_numpy(), feature_name=feats)
    dva = lgb.Dataset(va.select(feats).to_numpy().astype(float), va["y_net"].to_numpy(), reference=dtr)
    booster = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early, verbose=False)])
    pred = booster.predict(te.select(feats).to_numpy().astype(float), num_iteration=booster.best_iteration)
    metrics = evaluate(pred, te, pc.entry_edge_bps)
    metrics.update({"best_iteration": int(booster.best_iteration or rounds), "train_rows": tr.height, "val_rows": va.height})
    model_id = f"m{job_id:04d}-{hashlib.sha256(json.dumps([str(s) for s in sessions]).encode()).hexdigest()[:6]}"
    rel = f"models/{model_id}"
    d = Path(j.path.parent) / rel
    d.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(d / "model.txt"), num_iteration=booster.best_iteration)
    imp = dict(sorted(zip(feats, booster.feature_importance("gain").round(2).tolist()), key=lambda kv: -kv[1]))
    meta = {"model_id": model_id, "features": feats, "version_hash": current_version_hash(cfg), "feature_version": cfg.paper.feature_version,
            "labels": label_cfg(cfg), "sessions": {"train": [str(s) for s in tr_s], "val": [str(s) for s in va_s], "test": [str(s) for s in te_s]},
            "metrics": metrics, "feature_gain": imp, "lgbm": pc.lgbm, "git_commit": _git_commit(), "feed": "synthetic" if cfg.synthetic_mode else cfg.paper.feed}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    register_model(j, model_id, job_id, cfg.paper.feature_version, meta["version_hash"], rel, metrics, [str(s) for s in sessions])
    log.info("trained %s: %s", model_id, metrics)
    return {"model_id": model_id, "n_sessions": len(sessions), **metrics}
