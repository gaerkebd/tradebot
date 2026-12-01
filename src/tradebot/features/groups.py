"""Feature set v0 (~30 features). Every group is a pure, backward-looking function.

Decision time for a bar with start ts is ts + 1 minute (its close).
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from tradebot.features.registry import FeatureGroup, Inputs, Registry

RET_LAGS = [1, 5, 15, 30, 60]


def g_returns(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    lc = pl.col("adj_close").log()
    return df.with_columns([(lc - lc.shift(k)).over("session").alias(f"ret_{k}") for k in RET_LAGS])


def g_intraday(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    cum_pv = (pl.col("adj_vwap") * pl.col("adj_volume")).cum_sum().over("session")
    cum_v = pl.col("adj_volume").cum_sum().over("session")
    hi = pl.col("adj_high").cum_max().over("session")
    lo = pl.col("adj_low").cum_min().over("session")
    return df.with_columns(
        pl.when(cum_v > 0).then(pl.col("adj_close") / (cum_pv / cum_v) - 1.0).otherwise(None).alias("vwap_dist"),
        pl.when(hi > lo).then((pl.col("adj_close") - lo) / (hi - lo)).otherwise(0.5).alias("range_pos"),
    )


def g_gap(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    per = (
        df.group_by("session")
        .agg(pl.col("adj_close").last().alias("_last"), pl.col("adj_open").first().alias("_first_open"))
        .sort("session")
        .with_columns(pl.col("_last").shift(1).alias("_prev_close"))
    )
    out = df.join(per.select("session", "_first_open", "_prev_close"), on="session", how="left")
    return out.with_columns((pl.col("_first_open") / pl.col("_prev_close")).log().alias("gap")).drop("_first_open", "_prev_close")


def g_volatility(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    return df.with_columns(
        pl.col("ret_1").rolling_std(15, min_samples=8).over("session").alias("rv_15"),
        pl.col("ret_1").rolling_std(60, min_samples=30).over("session").alias("rv_60"),
    )


def g_volume(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    lv = pl.col("adj_volume").log1p()
    out = df.with_columns(lv.alias("_lv")).sort("minute_of_session", "session")
    out = out.with_columns(
        pl.col("_lv").rolling_mean(20, min_samples=5).shift(1).over("minute_of_session").alias("_m"),
        pl.col("_lv").rolling_std(20, min_samples=5).shift(1).over("minute_of_session").alias("_s"),
    ).sort("ts")
    cum_today = pl.col("adj_volume").cum_sum().over("session")
    return out.with_columns(
        pl.when(pl.col("_s") > 1e-9).then((pl.col("_lv") - pl.col("_m")) / pl.col("_s")).otherwise(0.0).alias("vol_z"),
        cum_today.log1p().alias("log_cum_volume"),
    ).drop("_lv", "_m", "_s")


def g_calendar(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    return df.with_columns(
        pl.col("minute_of_session").cast(pl.Float32).alias("minute_of_day"),
        (pl.col("minute_of_session") / pl.col("session_minutes")).alias("frac_of_session"),
        (pl.col("session_minutes") - pl.col("minute_of_session") - 1).cast(pl.Float32).alias("minutes_to_close"),
        pl.col("session").dt.weekday().cast(pl.Float32).alias("dow"),
        pl.col("half_day").cast(pl.Float32).alias("is_half_day"),
    )


def g_market(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    out = df.join(inp.market, on="ts", how="left")
    sec_col = f"sec_{inp.sector}_ret_15" if inp.sector else None
    rel = (pl.col("ret_15") - pl.col(sec_col)) if sec_col and sec_col in out.columns else (pl.col("ret_15") - pl.col("spy_ret_15"))
    keep = {"spy_ret_5", "spy_ret_15", "qqq_ret_15"}
    drop = [c for c in inp.market.columns if c != "ts" and c not in keep]
    return out.with_columns(rel.alias("rel_sector_15")).drop(drop)


def g_news(df: pl.DataFrame, inp: Inputs) -> pl.DataFrame:
    zero = [pl.lit(0.0).alias(c) for c in ["news_count_60", "news_sent_60", "news_premkt_count", "news_premkt_sent"]]
    if inp.news.height == 0:
        return df.with_columns(zero)
    n = inp.news.with_columns((pl.col("sentiment") * pl.col("relevance")).alias("_w"))
    # bar whose decision time (ts + 1m) is the first at or after availability
    n = n.with_columns(
        (pl.col("available_at").dt.truncate("1m") + pl.when(pl.col("available_at") == pl.col("available_at").dt.truncate("1m")).then(pl.duration(minutes=0)).otherwise(pl.duration(minutes=1)) - pl.duration(minutes=1)).alias("_bar_ts")
    )
    per_bar = n.group_by("_bar_ts").agg(pl.len().cast(pl.Float64).alias("_cnt"), pl.col("_w").sum().alias("_wsum"))
    out = df.join(per_bar, left_on="ts", right_on="_bar_ts", how="left").with_columns(
        pl.col("_cnt").fill_null(0.0), pl.col("_wsum").fill_null(0.0)
    ).sort("ts")
    out = out.with_columns(
        pl.col("_cnt").rolling_sum_by("ts", window_size="60m").alias("news_count_60"),
        pl.col("_wsum").rolling_sum_by("ts", window_size="60m").alias("news_sent_60"),
    ).drop("_cnt", "_wsum")
    # pre-market: available after the previous session's close and by this session's open
    s = inp.sessions.sort("open_ts").with_columns(pl.col("close_ts").shift(1).alias("_prev_close")).select("session", "open_ts", "_prev_close")
    pm = (
        n.sort("available_at")
        .join_asof(s, left_on="available_at", right_on="open_ts", strategy="forward")
        .filter(pl.col("session").is_not_null() & (pl.col("_prev_close").is_null() | (pl.col("available_at") > pl.col("_prev_close"))))
        .group_by("session")
        .agg(pl.len().cast(pl.Float64).alias("news_premkt_count"), pl.col("_w").sum().alias("news_premkt_sent"))
    )
    out = out.join(pm, on="session", how="left").with_columns(
        pl.col("news_premkt_count").fill_null(0.0), pl.col("news_premkt_sent").fill_null(0.0)
    )
    return out


def default_registry() -> Registry:
    r = Registry()
    r.add(FeatureGroup("returns", [f"ret_{k}" for k in RET_LAGS], "60 bars, same session", g_returns))
    r.add(FeatureGroup("intraday", ["vwap_dist", "range_pos"], "session to date", g_intraday))
    r.add(FeatureGroup("gap", ["gap"], "previous session close", g_gap))
    r.add(FeatureGroup("volatility", ["rv_15", "rv_60"], "60 bars, same session", g_volatility))
    r.add(FeatureGroup("volume", ["vol_z", "log_cum_volume"], "same minute, prior 20 sessions", g_volume))
    r.add(FeatureGroup("calendar", ["minute_of_day", "frac_of_session", "minutes_to_close", "dow", "is_half_day"], "none", g_calendar))
    r.add(FeatureGroup("market", ["spy_ret_5", "spy_ret_15", "qqq_ret_15", "rel_sector_15"], "60 bars of ETFs", g_market))
    r.add(FeatureGroup("news", ["news_count_60", "news_sent_60", "news_premkt_count", "news_premkt_sent"], "60 minutes + pre-market", g_news))
    return r


__all__ = ["default_registry", "timedelta"]
