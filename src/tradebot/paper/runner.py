"""The paper-trading loop: collect bars -> features -> strategies -> paper accounts -> journal.

One code path serves live trading and offline replay; only the poller (and the clock) differ.
Everything seen and done is written to the journal as it happens, so a crash loses nothing but
the minute in progress, and a restart resumes every account from its saved state.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl

from tradebot.data.calendar import sessions
from tradebot.data.schema import BAR_COLUMNS
from tradebot.features.compute import compute_features
from tradebot.features.groups import default_registry
from tradebot.paper.account import PaperAccount, Tick
from tradebot.paper.journal import Journal, epoch
from tradebot.paper.strategies import Ctx, Strategy, build_strategy

log = logging.getLogger("tradebot.paper")
UTC = timezone.utc


@dataclass
class Slot:
    strategy: Strategy
    account: PaperAccount


class PaperRunner:
    def __init__(self, cfg, source, journal: Journal, poller, now_fn=None, sleep_fn=time.sleep):
        self.cfg, self.src, self.j, self.poller = cfg, source, journal, poller
        self.now = now_fn or (lambda: datetime.now(UTC))
        self.sleep = sleep_fn
        self.symbols = sorted(cfg.symbols)
        self.is_etf = np.array([cfg.universe.is_etf(s) for s in self.symbols])
        self.reg = default_registry()
        self.feed = "synthetic" if cfg.synthetic_mode else cfg.paper.feed
        self.vol_mult = 1.0 if cfg.synthetic_mode or cfg.paper.feed == "sip" else cfg.paper.iex_volume_multiplier
        self.slots: list[Slot] = []
        self.bars = pl.DataFrame(schema=BAR_COLUMNS)
        self.splits = pl.DataFrame()
        self.sess_win = pl.DataFrame()
        self.session: date | None = None
        self._batch: dict | None = None
        self.run_id = journal.start_run("replay" if cfg.synthetic_mode else "live", self.feed, cfg.fingerprint())

    # ------------------------------------------------------------------ setup
    def _make_slots(self) -> None:
        from tradebot.pipeline.registry import shadow_models

        entries = list(self.cfg.paper.strategies)
        extra = []
        if self.cfg.paper.pipeline.auto_shadow:
            for m in shadow_models(self.j, self.cfg.paper.pipeline.max_shadow_models):
                extra.append((m["id"], m["path"]))
        slots = []
        for e in entries:
            slots.append(self._slot(build_strategy(e, self.cfg), e.initial_cash))
        for mid, path in extra:
            from tradebot.config import StrategyCfg

            e = StrategyCfg(name=f"model:{mid}", kind="model", params={"entry_edge_bps": self.cfg.paper.pipeline.entry_edge_bps})
            slots.append(self._slot(build_strategy(e, self.cfg, model_dir=path), None))
        names = [s.strategy.name for s in slots]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate strategy names: {names}")
        self.slots = slots

    def _slot(self, strat: Strategy, cash: float | None) -> Slot:
        acct = PaperAccount(strat.name, self.symbols, self.is_etf, self.cfg.sim, cash, strat.flatten_minutes)
        st = self.j.load_state(strat.name)
        if st:
            acct.load_state(st, date.fromisoformat(st["session"]))
            strat.set_state(st.get("strategy", {}))
        return Slot(strat, acct)

    def prepare_session(self, session: date) -> None:
        """Load warm-up history (fetching what the journal lacks) and build the strategy accounts."""
        self.session = session
        allsess = sessions(session - timedelta(days=45), session)
        self.sess_win = allsess.tail(self.cfg.paper.warmup_sessions + 1)
        first_open = self.sess_win["open_ts"][0]
        today_open = self.sess_win.filter(pl.col("session") == session)["open_ts"][0]
        have = self.j.read_bars(self.feed, first_open, today_open, self.symbols)
        want_days = self.sess_win.filter(pl.col("session") < session).height
        have_days = have.select(pl.col("ts").dt.date().n_unique()).item() if have.height else 0
        if have_days < want_days:
            log.info("warm-up: fetching %d sessions of bars for %d symbols", want_days, len(self.symbols))
            fresh = self.src.fetch_bars(self.symbols, first_open, today_open)
            self.j.upsert_bars(fresh, self.feed, replace=False)
            self.j.commit()
        self._load_splits(first_open, today_open)
        self.bars = self.j.read_bars(self.feed, first_open, None, self.symbols)
        self._make_slots()

    def _load_splits(self, start: datetime, end: datetime) -> None:
        try:
            self.j.upsert_splits(self.src.fetch_splits(self.symbols, start - timedelta(days=1), end + timedelta(days=2)))
            self.j.commit()
        except Exception as e:  # corporate actions are best-effort; features fall back to raw prices
            log.warning("could not fetch splits: %s", e)
        self.splits = self.j.read_splits()

    # ------------------------------------------------------------------ one minute
    def process_minute(self, m: datetime, trade: bool = True) -> dict:
        new = self.poller.bars_at(m)
        if new.height:
            self.j.upsert_bars(new, self.feed)
        if self._batch is not None:
            rows = self._batch.get(m, pl.DataFrame())
        else:
            if new.height:
                self.bars = pl.concat([self.bars, new.select(list(BAR_COLUMNS))]).unique(subset=["symbol", "ts"], keep="last", maintain_order=False)
            feats = compute_features(self.bars, self.sess_win, self.splits, self.cfg.universe, upto=m)
            rows = feats.filter(pl.col("ts") == m) if feats.height else feats
        by_sym = {r["symbol"]: r for r in rows.iter_rows(named=True)}
        N = len(self.symbols)

        def col(name: str, default=np.nan) -> np.ndarray:
            return np.array([by_sym[s][name] if s in by_sym and by_sym[s][name] is not None else default for s in self.symbols], dtype=float)

        sigma = np.where(np.isnan(col("rv_60")), col("rv_15"), col("rv_60"))
        any_row = next(iter(by_sym.values()), None)
        if any_row is None:  # no data at all for this minute
            self.j.commit()
            return {"ts": m, "rows": 0}
        mtc = int(any_row["session_minutes"] - any_row["minute_of_session"] - 1)
        tick = Tick(m, self.session, col("open"), col("close"), col("volume", 0.0) * self.vol_mult, sigma, mtc, mtc == 0)
        fmat = {c: col(c) for c in self.reg.columns}
        t = int(m.timestamp() // 60)
        eq_rows, ord_rows, dec_rows, equity = [], [], [], {}
        ts_i = epoch(m)
        for slot in self.slots:
            st, ac = slot.strategy, slot.account

            def decide(pos, eq, st=st):
                return st.on_bar(Ctx(m, self.symbols, fmat, tick.close, pos, eq, mtc, t))

            out = ac.step(tick, decide if trade else None)
            for o in out.orders:
                ord_rows.append((st.name, str(self.session), o.symbol, o.decision_ts, o.fill_ts, o.qty_requested, o.qty_filled,
                                 _f(o.ref_price), _f(o.fill_price), o.slippage, o.fee, o.status, int(o.forced)))
            if out.target is not None:
                score = st.last_score
                for i in np.nonzero(out.target != out.pos_before)[0]:
                    feat = {c: _f(fmat[c][i]) for c in self.reg.columns}
                    dec_rows.append((st.name, str(self.session), ts_i, self.symbols[i], float(out.pos_before[i]), float(out.target[i]),
                                     _f(score[i]) if score is not None else None, _f(tick.close[i]), json.dumps(feat)))
            eq_rows.append((st.name, ts_i, str(self.session), out.equity, out.cash, out.gross, out.n_pos))
            equity[st.name] = out.equity
            self.j.save_state(st.name, self.session, ts_i, {**ac.to_state(), "strategy": st.get_state()})
        self.j.log_orders(ord_rows)
        self.j.log_decisions(dec_rows)
        self.j.log_equity(eq_rows)
        self.j.commit()
        return {"ts": m, "rows": len(by_sym), "equity": equity, "orders": len(ord_rows), "decisions": len(dec_rows)}

    # ------------------------------------------------------------------ one session
    def run_session(self, session: date, on_minute=None) -> None:
        """Process every minute of `session`. Live: waits for each bar; replay: runs at full speed."""
        from tradebot.data.calendar import minute_grid

        self.prepare_session(session)
        s = self.sess_win.filter(pl.col("session") == session)
        open_ts, close_ts = s["open_ts"][0], s["close_ts"][0]
        self.poller.begin_session(open_ts, close_ts)
        self._batch = None
        if not self.poller.live:
            # Replay shortcut: features are point-in-time (leakage-probed), so one batch pass over the
            # session equals recomputing at every minute. Live mode always recomputes per minute.
            allb = pl.concat([self.bars.select(list(BAR_COLUMNS)), self.poller.session_bars.select(list(BAR_COLUMNS))]).unique(subset=["symbol", "ts"])
            f = compute_features(allb, self.sess_win, self.splits, self.cfg.universe)
            self._batch = {k[0]: v for k, v in f.filter(pl.col("session") == session).partition_by("ts", as_dict=True).items()}
        minutes = minute_grid(s)["ts"].to_list()
        done = self.j.conn.execute("SELECT MAX(ts) FROM equity WHERE session=?", (str(session),)).fetchone()[0]
        for m in minutes:
            if done is not None and epoch(m) <= done:
                continue
            if self.poller.live:
                ready = m + timedelta(seconds=60 + self.cfg.paper.poll_delay_seconds)
                while self.now() < ready:
                    self.sleep(min(30.0, max(0.5, (ready - self.now()).total_seconds())))
                on_time = self.now() < ready + timedelta(seconds=90)
                res = self.process_minute(m, trade=on_time)
                if res["rows"] == 0 or not on_time:
                    log.warning("minute %s: %s", m, "no data" if res["rows"] == 0 else "late; marked without trading")
            else:
                res = self.process_minute(m, True)
            if on_minute:
                on_minute(res)
            if self.poller.live and self.cfg.paper.capture_news and m.minute % 10 == 0:
                self.capture_news(m - timedelta(minutes=15), m + timedelta(minutes=1))

    def capture_news(self, start: datetime, end: datetime) -> int:
        if not self.cfg.paper.capture_news:
            return 0
        try:
            n = self.j.upsert_news(self.src.fetch_news(self.symbols, start, end))
            self.j.commit()
            return n
        except Exception as e:
            log.warning("news capture failed: %s", e)
            return 0


def _f(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def next_session(now: datetime, cal_days: int = 10) -> tuple[date, datetime, datetime]:
    """The session that is open now, or the next one to open."""
    s = sessions(now.date() - timedelta(days=1), now.date() + timedelta(days=cal_days))
    r = s.filter(pl.col("close_ts") > now).sort("open_ts").row(0, named=True)
    return r["session"], r["open_ts"], r["close_ts"]
