"""SQLite journal: the single source of truth for everything the paper trader sees and does.

Tables
  bars          every 1-minute bar received (live), per feed; reconciled after the close
  news          raw headlines (no labels)
  splits        corporate-action splits for the universe (for forward adjustment)
  decisions     every strategy decision that changed a target, with the features it saw
  orders        every order and how it filled (price, slippage, fee, forced close)
  equity        per-minute equity of every strategy account
  account_state last full state of each account (crash-safe resume)
  sessions      per-session status and summary
  training_jobs / models   the training queue and model registry (see tradebot.pipeline)

Timestamps are stored as integer epoch SECONDS (UTC).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from tradebot.data.schema import BAR_COLUMNS, NEWS_COLUMNS, SPLIT_COLUMNS, TS, conform, empty

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars(
  feed TEXT NOT NULL, symbol TEXT NOT NULL, ts INTEGER NOT NULL,
  open REAL, high REAL, low REAL, close REAL, volume REAL, vwap REAL, trade_count REAL,
  received_at INTEGER, PRIMARY KEY(feed, symbol, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS news(
  id INTEGER NOT NULL, symbol TEXT NOT NULL, created_at INTEGER NOT NULL,
  headline TEXT, summary TEXT, source TEXT, PRIMARY KEY(id, symbol)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS splits(symbol TEXT NOT NULL, ex_date TEXT NOT NULL, ratio REAL NOT NULL, PRIMARY KEY(symbol, ex_date));
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, strategy TEXT NOT NULL, session TEXT NOT NULL, ts INTEGER NOT NULL,
  symbol TEXT NOT NULL, position REAL, target REAL, score REAL, price REAL, features TEXT);
CREATE INDEX IF NOT EXISTS ix_decisions ON decisions(strategy, session);
CREATE TABLE IF NOT EXISTS orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT, strategy TEXT NOT NULL, session TEXT NOT NULL, symbol TEXT NOT NULL,
  decision_ts INTEGER NOT NULL, fill_ts INTEGER, qty_requested REAL, qty_filled REAL,
  ref_price REAL, fill_price REAL, slippage REAL, fee REAL, status TEXT, forced INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_orders ON orders(strategy, session);
CREATE TABLE IF NOT EXISTS equity(
  strategy TEXT NOT NULL, ts INTEGER NOT NULL, session TEXT NOT NULL, equity REAL, cash REAL, gross REAL, n_pos INTEGER,
  PRIMARY KEY(strategy, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS account_state(strategy TEXT PRIMARY KEY, session TEXT, ts INTEGER, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(session TEXT PRIMARY KEY, status TEXT NOT NULL, updated_at INTEGER, summary TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started_at INTEGER, mode TEXT, feed TEXT, config_fingerprint TEXT, git_commit TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS training_jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at INTEGER, started_at INTEGER, finished_at INTEGER,
  kind TEXT, status TEXT, trigger TEXT, params TEXT, result TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, created_at INTEGER, job_id INTEGER, feature_version TEXT, version_hash TEXT,
  path TEXT, metrics TEXT, status TEXT, sessions TEXT);
"""


class JournalLocked(RuntimeError):
    pass


class ProcessLock:
    """One writer per data directory. Two daemons on one journal would double-trade every account."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._fh = None

    def __enter__(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w")
        try:
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fh.close()
            raise JournalLocked(f"another tradebot process is already using {self.path.parent}; stop it first") from None
        self._fh.write(str(__import__("os").getpid()))
        self._fh.flush()
        return self

    def __exit__(self, *exc):
        import fcntl

        if self._fh:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()


def epoch(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def from_epoch(v: int) -> datetime:
    return datetime.fromtimestamp(int(v), tz=timezone.utc)


def now_epoch() -> int:
    return int(datetime.now(timezone.utc).timestamp())


class Journal:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ generic
    def query(self, sql: str, params: tuple = ()) -> pl.DataFrame:
        cur = self.conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return pl.DataFrame(rows, schema=cols, orient="row", infer_schema_length=None) if rows else pl.DataFrame(schema=cols)

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------------ bars
    def upsert_bars(self, df: pl.DataFrame, feed: str, replace: bool = True) -> int:
        """Insert bars. replace=False keeps the first bar received for a (symbol, ts)."""
        if df.is_empty():
            return 0
        d = conform(df, BAR_COLUMNS).with_columns(pl.col("ts").dt.epoch("s").alias("ts"))
        recv = now_epoch()
        rows = [(feed, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], recv) for r in d.iter_rows()]
        verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
        self.conn.executemany(f"{verb} INTO bars VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def read_bars(self, feed: str, start: datetime | None = None, end: datetime | None = None, symbols: list[str] | None = None) -> pl.DataFrame:
        """Bars with start <= ts < end."""
        sql, p = "SELECT symbol, ts, open, high, low, close, volume, vwap, trade_count FROM bars WHERE feed=?", [feed]
        if start is not None:
            sql += " AND ts>=?"
            p.append(epoch(start))
        if end is not None:
            sql += " AND ts<?"
            p.append(epoch(end))
        if symbols:
            sql += f" AND symbol IN ({','.join('?' * len(symbols))})"
            p += list(symbols)
        df = self.query(sql + " ORDER BY symbol, ts", tuple(p))
        if df.is_empty():
            return empty(BAR_COLUMNS)
        df = df.with_columns(pl.from_epoch("ts", "s").dt.replace_time_zone("UTC").dt.cast_time_unit("us"))
        return conform(df, BAR_COLUMNS)

    def last_bar_ts(self, feed: str, start: datetime, end: datetime) -> datetime | None:
        r = self.conn.execute("SELECT MAX(ts) FROM bars WHERE feed=? AND ts>=? AND ts<?", (feed, epoch(start), epoch(end))).fetchone()[0]
        return from_epoch(r) if r is not None else None

    # ------------------------------------------------------------------ news / splits
    def upsert_news(self, df: pl.DataFrame) -> int:
        if df.is_empty():
            return 0
        d = conform(df, NEWS_COLUMNS).with_columns(pl.col("created_at").dt.epoch("s"))
        before = self.conn.total_changes
        self.conn.executemany("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?)", list(d.iter_rows()))
        return self.conn.total_changes - before

    def upsert_splits(self, df: pl.DataFrame) -> None:
        if df.is_empty():
            return
        rows = [(s, str(d), float(r)) for s, d, r in conform(df, SPLIT_COLUMNS).iter_rows()]
        self.conn.executemany("INSERT OR REPLACE INTO splits VALUES (?,?,?)", rows)

    def read_splits(self) -> pl.DataFrame:
        df = self.query("SELECT symbol, ex_date, ratio FROM splits")
        if df.is_empty():
            return empty(SPLIT_COLUMNS)
        return conform(df.with_columns(pl.col("ex_date").str.to_date()), SPLIT_COLUMNS)

    # ------------------------------------------------------------------ trading records
    def log_decisions(self, rows: list[tuple]) -> None:
        self.conn.executemany(
            "INSERT INTO decisions(strategy,session,ts,symbol,position,target,score,price,features) VALUES (?,?,?,?,?,?,?,?,?)", rows)

    def log_orders(self, rows: list[tuple]) -> None:
        self.conn.executemany(
            "INSERT INTO orders(strategy,session,symbol,decision_ts,fill_ts,qty_requested,qty_filled,ref_price,fill_price,slippage,fee,status,forced)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def log_equity(self, rows: list[tuple]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO equity VALUES (?,?,?,?,?,?,?)", rows)

    def save_state(self, strategy: str, session: date, ts: int, state: dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO account_state VALUES (?,?,?,?)", (strategy, str(session), ts, json.dumps(state)))

    def load_state(self, strategy: str) -> dict | None:
        r = self.conn.execute("SELECT session, ts, state FROM account_state WHERE strategy=?", (strategy,)).fetchone()
        return None if r is None else {"session": r[0], "ts": r[1], **json.loads(r[2])}

    # ------------------------------------------------------------------ sessions
    def set_session(self, session: date, status: str, summary: dict | None = None) -> None:
        self.conn.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?)", (str(session), status, now_epoch(), json.dumps(summary or {}, default=str)))
        self.conn.commit()

    def session_status(self, session: date) -> str | None:
        r = self.conn.execute("SELECT status FROM sessions WHERE session=?", (str(session),)).fetchone()
        return r[0] if r else None

    def sessions_with_status(self, status: str) -> list[date]:
        return [date.fromisoformat(r[0]) for r in self.conn.execute("SELECT session FROM sessions WHERE status=? ORDER BY session", (status,))]

    def start_run(self, mode: str, feed: str, fingerprint: str, note: str = "") -> int:
        cur = self.conn.execute("INSERT INTO runs(started_at,mode,feed,config_fingerprint,git_commit,note) VALUES (?,?,?,?,?,?)",
                                (now_epoch(), mode, feed, fingerprint, _git_commit(), note))
        self.conn.commit()
        return int(cur.lastrowid)


def _git_commit() -> str:
    try:
        import subprocess

        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    except Exception:
        return "nogit"


_ = TS  # re-exported for callers building frames
