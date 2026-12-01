"""Performance metrics computed from simulator output, after all costs."""
from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats as st


def round_trips(fills: pl.DataFrame) -> pl.DataFrame:
    """Group fills into round trips per symbol (flat -> open -> flat). PnL includes slippage and fees."""
    if fills.height == 0:
        return pl.DataFrame(schema={"i": pl.Int64, "t_open": pl.Int64, "t_close": pl.Int64, "pnl": pl.Float64})
    f = fills.sort("i", "t_fill").with_columns(pl.col("qty").cum_sum().over("i").alias("pos"))
    f = f.with_columns(
        (pl.col("pos").shift(1).over("i").fill_null(0.0).abs() < 1e-9).cast(pl.Int64).alias("starts")
    ).with_columns(pl.col("starts").cum_sum().over("i").alias("trip"))
    trips = f.group_by("i", "trip").agg(
        pl.col("t_fill").min().alias("t_open"),
        pl.col("t_fill").max().alias("t_close"),
        (-(pl.col("qty") * pl.col("price")) - pl.col("fee")).sum().alias("pnl"),
        (pl.col("pos").last().abs() < 1e-9).alias("closed"),
    )
    return trips.filter(pl.col("closed")).drop("closed", "trip").sort("t_open")


def summarize(res, initial: float) -> dict:
    eq = res.equity
    se, s0 = res.session_equity, res.session_start_equity[: len(res.session_equity)]
    daily = se / s0 - 1.0 if len(se) else np.array([])
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([initial])
    mdd = float(np.max((peak - eq) / peak)) if len(eq) else 0.0
    trips = round_trips(res.fills)
    pnl = trips["pnl"].to_numpy() if trips.height else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    sd = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    out = {
        "net_pnl": float(res.stats["net_pnl"]),
        "return_pct": float(res.stats["net_pnl"] / initial * 100),
        "sessions": int(len(daily)),
        "sharpe": float(np.mean(daily) / sd * math.sqrt(252)) if sd > 0 else 0.0,
        "daily_sr": float(np.mean(daily) / sd) if sd > 0 else 0.0,
        "max_drawdown_pct": mdd * 100,
        "trades": int(len(pnl)),
        "hit_rate": float(len(wins) / len(pnl)) if len(pnl) else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("inf") if len(wins) else 0.0,
        "fees": float(res.stats["fees"]),
        "slippage": float(res.stats["slippage"]),
        "costs": float(res.stats["fees"] + res.stats["slippage"]),
        "gross_pnl": float(res.stats["net_pnl"] + res.stats["fees"] + res.stats["slippage"]),
        "daily_turnover": float(res.stats["traded_notional"] / initial / max(len(daily), 1)),
        "skew": float(st.skew(daily)) if len(daily) > 2 else 0.0,
        "kurtosis": float(st.kurtosis(daily, fisher=False)) if len(daily) > 3 else 3.0,
        "halts": int(res.stats["halts"]),
        "overnight_positions": int(res.stats["overnight_positions"]),
    }
    return out


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, sr_var_across_trials: float | None, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey & Lopez de Prado (2014). `sr` is per-period (daily, not annualized).
    Probability that the true Sharpe exceeds what the best of n_trials would show by luck."""
    if n_obs < 3:
        return float("nan")
    n_trials = max(int(n_trials), 1)
    v = sr_var_across_trials if sr_var_across_trials and sr_var_across_trials > 0 else 1.0 / n_obs
    g = 0.5772156649
    if n_trials > 1:
        sr0 = math.sqrt(v) * ((1 - g) * st.norm.ppf(1 - 1.0 / n_trials) + g * st.norm.ppf(1 - 1.0 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr))
    return float(st.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / denom))
