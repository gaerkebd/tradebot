"""Bar validation: schema, keys, OHLC sanity, session coverage, unexplained jumps.

Problems are REPORTED, not silently fixed. Hard errors (schema, duplicate keys, broken
OHLC) block the clean store; coverage and jumps are measured against thresholds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandera.polars as pa
import polars as pl

BAR_SCHEMA = pa.DataFrameSchema(
    {
        "symbol": pa.Column(pl.String, nullable=False),
        "ts": pa.Column(pl.Datetime("us", "UTC"), nullable=False),
        "open": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False),
        "high": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False),
        "low": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False),
        "close": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False),
        "volume": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "vwap": pa.Column(pl.Float64, nullable=True),
        "trade_count": pa.Column(pl.Float64, nullable=True),
    },
    strict=False,
)


@dataclass
class SymbolReport:
    symbol: str
    rows: int = 0
    schema_errors: list[str] = field(default_factory=list)
    duplicate_keys: int = 0
    unsorted: int = 0
    ohlc_violations: int = 0
    expected_minutes: int = 0
    present_minutes: int = 0
    coverage: float = 0.0
    min_coverage: float = 0.0
    gap_days: list[dict] = field(default_factory=list)  # worst days by missing minutes
    jumps_flagged: list[dict] = field(default_factory=list)
    outside_session_rows: int = 0

    @property
    def hard_ok(self) -> bool:
        return not self.schema_errors and self.duplicate_keys == 0 and self.ohlc_violations == 0 and self.unsorted == 0

    @property
    def coverage_ok(self) -> bool:
        return self.coverage >= self.min_coverage

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hard_ok"], d["coverage_ok"] = self.hard_ok, self.coverage_ok
        return d


def validate_symbol(
    df: pl.DataFrame,
    grid: pl.DataFrame,
    symbol: str,
    min_coverage: float,
    jump_pct: float,
    split_dates: set | None = None,
    max_listed: int = 20,
) -> SymbolReport:
    """`df`: one symbol's bars (with `session`); `grid`: expected minutes (ts, session)."""
    rep = SymbolReport(symbol=symbol, rows=df.height, min_coverage=min_coverage)
    try:
        BAR_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:  # pragma: no cover - message formatting only
        rep.schema_errors = [str(x)[:300] for x in str(e).splitlines()[:10]]
    except pa.errors.SchemaError as e:  # pragma: no cover
        rep.schema_errors = [str(e)[:300]]
    if df.is_empty():
        rep.expected_minutes = grid.height
        return rep
    rep.duplicate_keys = df.height - df.select("symbol", "ts").unique().height
    diffs = df["ts"].diff().dt.total_microseconds().drop_nulls()
    rep.unsorted = int((diffs <= 0).sum())
    rep.ohlc_violations = int(
        df.select(
            (
                (pl.col("low") > pl.min_horizontal("open", "close") + 1e-9)
                | (pl.col("high") < pl.max_horizontal("open", "close") - 1e-9)
                | (pl.col("low") > pl.col("high"))
            ).sum()
        ).item()
    )
    present = grid.join(df.select("ts").unique(), on="ts", how="semi")
    rep.expected_minutes, rep.present_minutes = grid.height, present.height
    rep.coverage = rep.present_minutes / max(rep.expected_minutes, 1)
    rep.outside_session_rows = df.join(grid.select("ts"), on="ts", how="anti").height
    per_day = (
        grid.group_by("session").len("expected")
        .join(present.group_by("session").len("present"), on="session", how="left")
        .with_columns(pl.col("present").fill_null(0), (pl.col("expected") - pl.col("present").fill_null(0)).alias("missing"))
        .filter(pl.col("missing") > 0)
        .sort("missing", descending=True)
    )
    rep.gap_days = [
        {"session": str(r["session"]), "missing": int(r["missing"]), "expected": int(r["expected"])}
        for r in per_day.head(max_listed).iter_rows(named=True)
    ]
    j = (
        df.sort("ts")
        .with_columns((pl.col("close") / pl.col("close").shift(1) - 1).alias("_ret"), pl.col("session").shift(1).alias("_prev_s"))
        .filter(pl.col("_ret").abs() > jump_pct)
    )
    split_dates = split_dates or set()
    for r in j.iter_rows(named=True):
        explained = r["session"] in split_dates and r["_prev_s"] != r["session"]
        if not explained:
            rep.jumps_flagged.append({"ts": str(r["ts"]), "ret": round(float(r["_ret"]), 4)})
            if len(rep.jumps_flagged) >= max_listed:
                break
    return rep
