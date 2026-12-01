"""NYSE trading calendar. All timestamps are UTC, bar timestamps mark the bar START.

A 1-minute bar with ts = 14:30 UTC covers [14:30, 14:31). Its close is known at 14:31,
which is the earliest *decision time* for anything computed from that bar.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd
import polars as pl

UTC = "UTC"
TS = pl.Datetime("us", UTC)


@lru_cache(maxsize=1)
def _xnys():
    return xcals.get_calendar("XNYS", start="2005-01-01")


def sessions(start: str | date, end: str | date) -> pl.DataFrame:
    """One row per session: session (date), open_ts, close_ts (UTC), minutes, half_day."""
    cal = _xnys()
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    days = cal.sessions_in_range(s, e)
    if len(days) == 0:
        return pl.DataFrame(
            schema={"session": pl.Date, "open_ts": TS, "close_ts": TS, "minutes": pl.Int32, "half_day": pl.Boolean}
        )
    opens = pd.DatetimeIndex([cal.session_open(d) for d in days])
    closes = pd.DatetimeIndex([cal.session_close(d) for d in days])
    minutes = ((closes - opens).total_seconds() // 60).astype(int)
    df = pl.DataFrame(
        {
            "session": [d.date() for d in days],
            "open_ts": opens.tz_convert("UTC"),
            "close_ts": closes.tz_convert("UTC"),
            "minutes": minutes,
        }
    ).with_columns(
        pl.col("open_ts").dt.cast_time_unit("us"),
        pl.col("close_ts").dt.cast_time_unit("us"),
        pl.col("minutes").cast(pl.Int32),
    )
    return df.with_columns((pl.col("minutes") < 390).alias("half_day"))


def minute_grid(sess: pl.DataFrame) -> pl.DataFrame:
    """Every expected regular-hours bar start timestamp, with its session and minute index."""
    parts = []
    for row in sess.iter_rows(named=True):
        n = int(row["minutes"])
        parts.append(
            pl.DataFrame(
                {
                    "ts": pl.datetime_range(
                        row["open_ts"], row["close_ts"] - timedelta(minutes=1), "1m", eager=True, time_zone=UTC
                    ).dt.cast_time_unit("us"),
                    "session": [row["session"]] * n,
                    "minute_of_session": list(range(n)),
                    "session_minutes": [n] * n,
                }
            )
        )
    if not parts:
        return pl.DataFrame(schema={"ts": TS, "session": pl.Date, "minute_of_session": pl.Int64, "session_minutes": pl.Int64})
    return pl.concat(parts)


def last_completed_session(today: date | None = None) -> date:
    cal = _xnys()
    t = pd.Timestamp(today or date.today())
    prev = cal.date_to_session(t, direction="previous")
    if prev == t:  # today is a session; may still be open
        prev = cal.previous_session(t)
    return prev.date()


def attach_session(df: pl.DataFrame, sess: pl.DataFrame) -> pl.DataFrame:
    """Attach session, minute_of_session, session_minutes, close_ts and drop bars outside regular hours."""
    s = sess.select("session", "open_ts", "close_ts", "minutes").sort("open_ts")
    out = (
        df.sort("ts")
        .join_asof(s, left_on="ts", right_on="open_ts", strategy="backward")
        .filter(pl.col("ts") < pl.col("close_ts"))
        .with_columns(
            ((pl.col("ts") - pl.col("open_ts")).dt.total_minutes()).cast(pl.Int32).alias("minute_of_session"),
            pl.col("minutes").alias("session_minutes"),
        )
        .drop("open_ts", "minutes")
    )
    return out
