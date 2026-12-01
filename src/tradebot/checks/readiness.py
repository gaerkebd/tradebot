"""`make readiness`: every check must pass before serious model training starts.

Writes readiness_report.md (+ .json) with each check's result, the data snapshot hash and the
git commit. One failure = no training: fix it and re-run the whole gate.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from tradebot.config import ROOT


@dataclass
class Check:
    group: str
    name: str
    condition: str
    ok: bool = False
    detail: str = ""
    seconds: float = 0.0
    skipped: bool = False
    extra: dict = field(default_factory=dict)


def _run(check: Check, fn) -> Check:
    t0 = time.time()
    try:
        res = fn()
        if isinstance(res, tuple):
            check.ok, check.detail = bool(res[0]), str(res[1])
            if len(res) > 2:
                check.extra = res[2]
        else:
            check.ok = bool(res)
    except Exception as e:
        check.ok = False
        check.detail = f"{type(e).__name__}: {e}"[:500] + "\n" + traceback.format_exc(limit=3)[-600:]
    check.seconds = round(time.time() - t0, 1)
    return check


# ---------------------------------------------------------------- data
def c_validation(cfg):
    p = Path(cfg.data.paths.clean) / "_validation.json"
    if not p.exists():
        return False, "no _validation.json (run make clean-data)"
    v = json.loads(p.read_text())
    worst = sorted(((s, r["coverage"]) for s, r in v["symbols"].items()), key=lambda x: x[1])[:3]
    jumps = sum(len(r["jumps_flagged"]) for r in v["symbols"].values())
    ok = v["hard_errors"] == 0 and not v["coverage_failures"]
    return ok, (f"hard errors {v['hard_errors']}, coverage failures {v['coverage_failures']}, "
                f"lowest coverage {[(s, round(c, 4)) for s, c in worst]}, unexplained jumps flagged for review: {jumps}")


def c_snapshot(cfg):
    from tradebot.data.store import verify_snapshot

    ok, h, probs = verify_snapshot(cfg.data.paths.clean)
    return ok, f"snapshot {h}" + (f"; problems: {probs[:5]}" if probs else "")


def c_features_current(cfg):
    from tradebot.data.store import current_snapshot_hash
    from tradebot.features.build import features_dir, verify_features

    ok, probs = verify_features(cfg)
    meta = json.loads((features_dir(cfg) / "_meta.json").read_text())
    same = meta["snapshot"] == current_snapshot_hash(cfg.data.paths.clean)
    return ok and same, f"{len(meta['files'])} feature files, built from snapshot {meta['snapshot']}" + (f"; {probs[:3]}" if probs else "")


def c_split_continuity(cfg):
    from tradebot.features.build import load_features

    sp_path = Path(cfg.data.paths.clean) / "splits.parquet"
    splits = pl.read_parquet(sp_path) if sp_path.exists() else pl.DataFrame()
    if splits.is_empty():
        return True, "no splits in range"
    details, ok = [], True
    for r in splits.iter_rows(named=True):
        try:
            f = load_features(cfg, [r["symbol"]], columns=["symbol", "session", "gap", "close"])
        except FileNotFoundError:
            continue
        days = f.group_by("session").agg(pl.col("gap").first(), pl.col("close").first()).sort("session")
        on = days.filter(pl.col("session") == r["ex_date"])
        if on.is_empty():
            continue
        g = abs(float(on["gap"][0]))
        typical = float(days["gap"].abs().quantile(0.99))
        good = g <= max(typical, 0.05)
        ok &= good
        details.append(f"{r['symbol']} {r['ex_date']} ratio {r['ratio']}: adjusted gap {g:.4f} (99th pct {typical:.4f})")
    return ok, "; ".join(details) or "splits outside feature range"


# ---------------------------------------------------------------- leakage
def _probe_inputs(cfg, n_sessions: int):
    from tradebot.data.schema import SPLIT_COLUMNS
    from tradebot.data.store import read_optional
    from tradebot.features.build import _probe_slice, build_inputs, labeled_news, market_context, session_range

    clean = cfg.data.paths.clean
    sess = session_range(clean)
    sp = read_optional(Path(clean) / "splits.parquet", SPLIT_COLUMNS)
    ctx = market_context(clean, cfg, sess, sp)
    news = labeled_news(clean)
    present = [s for s in cfg.universe.symbols if any((Path(clean) / "bars" / f"symbol={s}").glob("*"))]
    news_syms = news.group_by("symbol").len().sort("len", descending=True)["symbol"].to_list() if news.height else []
    stocks = [s for s in present if not cfg.universe.is_etf(s)]
    pick = list(dict.fromkeys([*(sp["symbol"].to_list() if sp.height else []), *(news_syms[:1]), *(stocks[:1]), "SPY"]))
    pick = [s for s in pick if s in present][:4]
    out = []
    for s in pick:
        inp = build_inputs(cfg, s, sess, sp, ctx, news)
        if inp is not None:
            out.append((s, _probe_slice(inp, n_sessions)))
    return out


def c_truncation(cfg, cuts: int, shuffle: bool):
    from tradebot.features.groups import default_registry
    from tradebot.features.registry import probe

    reg = default_registry()
    items = _probe_inputs(cfg, 25)
    per = max(1, cuts // max(len(items), 1))
    bad = {}
    for i, (s, inp) in enumerate(items):
        b = probe(reg, inp, cuts=per, seed=100 + i, shuffle_future=shuffle)
        if b:
            bad[s] = b[:5]
    total = per * len(items)
    return not bad, f"{total} cut points across {[s for s, _ in items]}" + (f"; DIFFERENCES {bad}" if bad else "; no feature changed")


def c_canary(cfg):
    from tradebot.features.groups import default_registry
    from tradebot.features.registry import FeatureGroup, LeakageError

    items = _probe_inputs(cfg, 12)
    reg = default_registry()
    canary = FeatureGroup("canary_future_label", ["canary"], "none (cheats)",
                          lambda d, i: d.with_columns(pl.col("adj_close").shift(-15).over("session").alias("canary")))
    try:
        reg.add(canary, probe_inputs=items[0][1])
    except LeakageError as e:
        return True, f"refused: {str(e)[:120]}"
    return False, "registry ACCEPTED a feature copied from the future"


def c_random_label(cfg, folds: int):
    from tradebot.train.loop import walk_forward

    s = walk_forward(cfg, shuffle_labels=True, baselines=False, record_trial=False, max_folds=folds, track=False)
    auc = s["auc_mean"]
    auc_ok = (math.isnan(auc) and s["trades"] == 0) or abs(auc - 0.5) <= 0.02
    pnl_ok = s["net_pnl"] <= 0.0
    return auc_ok and pnl_ok, f"AUC {auc:.4f} (need 0.50 ± 0.02), net PnL {s['net_pnl']:.2f} (need <= 0), trades {s['trades']}, costs {s['costs']:.2f}"


def c_news_timing(cfg, n_rows: int = 500):
    from tradebot.features.build import labeled_news, load_features
    from tradebot.data.calendar import sessions as get_sessions

    news = labeled_news(cfg.data.paths.clean)
    if news.height == 0:
        return True, "no labeled news in store (news features are all zero)"
    sym = news.group_by("symbol").len().sort("len", descending=True)["symbol"][0]
    f = load_features(cfg, [sym], columns=["ts", "session", "news_count_60", "news_premkt_count"])
    rng = np.random.default_rng(3)
    rows = f.sample(n=min(n_rows, f.height), seed=3)
    s = get_sessions(f["session"].min(), f["session"].max()).sort("open_ts").with_columns(pl.col("close_ts").shift(1).alias("prev_close"))
    s_map = {r["session"]: r for r in s.iter_rows(named=True)}
    a = news.filter(pl.col("symbol") == sym)["available_at"].to_numpy()
    mismatch = 0
    future = 0
    for r in rows.iter_rows(named=True):
        ts = np.datetime64(r["ts"].replace(tzinfo=None), "us")
        so = s_map[r["session"]]
        open_ts = np.datetime64(so["open_ts"].replace(tzinfo=None), "us")
        hi = ts + np.timedelta64(1, "m")  # decision time = bar close
        lo = max(hi - np.timedelta64(60, "m"), open_ts)  # the 60 minutes ending at the decision
        expect = int(((a > lo) & (a <= hi)).sum())
        if expect != int(round(r["news_count_60"])):
            mismatch += 1
        prev = so["prev_close"]
        pm_lo = np.datetime64(prev.replace(tzinfo=None), "us") if prev is not None else np.datetime64("1970-01-01", "us")
        pm = int(((a > pm_lo) & (a <= open_ts)).sum())
        if pm != int(round(r["news_premkt_count"])):
            mismatch += 1
        # any headline counted that was available after the decision time would show as excess count
        if int(round(r["news_count_60"])) > int(((a > lo) & (a <= hi)).sum()):
            future += 1
    _ = rng
    return mismatch == 0 and future == 0, f"{rows.height} rows of {sym} recomputed by brute force: {mismatch} mismatches, {future} future reads"


def c_purge(cfg):
    from tradebot.features.build import load_features
    from tradebot.train.loop import all_sessions
    from tradebot.train.splits import make_folds

    folds, vault = make_folds(all_sessions(cfg), cfg.train.splits)
    if not folds:
        return False, "no folds (not enough history)"
    bad = []
    for fo in folds:
        for (a, b) in ((fo.train, fo.val), (fo.val, fo.test)):
            left = load_features(cfg, start=a[0], end=a[1], columns=["label_end"])["label_end"].max()
            right = load_features(cfg, start=b[0], end=b[1], columns=["ts"])["ts"].min()
            if left is None or right is None or not left < right:
                bad.append((fo.k, str(left), str(right)))
        te_end = fo.test[1]
        if te_end > vault:
            bad.append((fo.k, "test overlaps vault", str(vault)))
    return not bad, f"{len(folds)} folds, vault starts {vault}" + (f"; OVERLAPS {bad}" if bad else "; no label window overlaps a later block")


# ---------------------------------------------------------------- simulator
def c_golden(cfg):
    from tradebot.checks.golden import scenarios

    res = scenarios()
    failed = [(n, d) for n, ok, d in res if not ok]
    return not failed, f"{len(res) - len(failed)}/{len(res)} scenarios match" + (f"; FAILED {failed}" if failed else "")


def c_invariants(cfg, n: int):
    from tradebot.checks.golden import base_cfg, market
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import Scripted

    rng = np.random.default_rng(11)
    for k in range(n):
        allow_short = bool(k % 2)
        sc = base_cfg(allow_short=allow_short, fractional_shares=bool(k % 3 == 0), impact_coef=float(rng.uniform(0, 0.3)),
                      participation_cap=float(rng.uniform(0.01, 1.0)), max_position_frac=float(rng.uniform(0.05, 1.0)))
        T = 20
        drift = np.exp(np.cumsum(rng.normal(0, 0.01, T)))
        m = market(open_a={t: 100 * drift[t] * float(rng.uniform(0.995, 1.005)) for t in range(T)},
                   close_a={t: 100 * drift[t] for t in range(T)},
                   vol_a={t: float(rng.choice([0.0, 50.0, 500.0, 1e5])) for t in range(T)}, sigma_a=0.001)
        script = {int(t): np.array([rng.normal(0, 60), rng.normal(0, 60)]) for t in rng.integers(0, T, 8)}
        Simulator(sc, m).run(Scripted(script))  # Portfolio.check raises on any broken identity
    return True, f"{n} random order streams; cash + positions = equity held on every bar"


def _window(cfg, months: int = 3):
    from tradebot.features.build import load_features
    from tradebot.sim.engine import arrays_from_frame
    from tradebot.train.loop import all_sessions

    ss = all_sessions(cfg)
    start = ss[max(0, len(ss) - 1 - 21 * months)]
    df = load_features(cfg, start=start, columns=["symbol", "ts", "session", "minute_of_session", "session_minutes", "open", "high", "low", "close", "volume", "rv_60", "rv_15", "ret_15"])
    return arrays_from_frame(df, cfg.universe.is_etf, ["ret_15"])


def c_zero_cost(cfg, m):
    from tradebot.config import SimCfg
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import SessionHold

    sc = SimCfg(**cfg.sim.model_dump())
    sc.costs.half_spread_bps_etf = sc.costs.half_spread_bps_stock = 0.0
    sc.costs.impact_coef = sc.costs.sec_fee_per_million = sc.costs.taf_per_share = 0.0
    sc.costs.participation_cap = 1.0
    sc.fractional_shares = True
    sc.risk.max_position_frac = sc.risk.max_gross_frac = 1.0
    sc.risk.daily_loss_limit_frac = 1.0
    i = m.symbols.index("SPY")
    res = Simulator(sc, m).run(SessionHold(i, 1.0))
    # expected: per session, buy at the open of bar 1, sell at the open of the first bar after the flatten decision
    exp = sc.initial_cash
    fw = sc.risk.flatten_minutes_before_close
    starts = np.r_[0, np.nonzero(m.session_id[1:] != m.session_id[:-1])[0] + 1]
    for a in starts:
        sess = m.session_id == m.session_id[a]
        idx = np.nonzero(sess)[0]
        t_in = idx[1]
        t_dec_out = idx[np.argmax(m.minutes_to_close[idx] < fw)]
        t_out = t_dec_out + 1
        exp *= m.open[t_out, i] / m.open[t_in, i]
    got = res.equity[-1]
    rel = abs(got / exp - 1)
    return rel <= 0.001, f"simulated {got:.2f} vs SPY open-to-open replay {exp:.2f} (diff {rel * 100:.4f}%, need <= 0.1%)"


def _mom_run(cfg, m, mult: float = 1.0):
    from tradebot.config import SimCfg
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import HoldingSignal
    from tradebot.train.loop import sizing

    sc = SimCfg(**cfg.sim.model_dump())
    sc.costs.slippage_multiplier = mult
    entry = np.nan_to_num(m.extra["ret_15"]) > cfg.train.baselines.momentum_threshold
    size = sizing(cfg, m.sigma, float(np.nanmedian(m.sigma)))
    return Simulator(sc, m).run(HoldingSignal(entry, cfg.train.policy.hold_minutes, size), check_every=10)


def c_cost_monotonic(cfg, m):
    mults = [0.0, 0.5, 1.0, 2.0, 4.0]
    pnls = [_mom_run(cfg, m, k).stats["net_pnl"] for k in mults]
    ok = all(pnls[i + 1] <= pnls[i] + 1e-6 for i in range(len(pnls) - 1))
    return ok, "net PnL by slippage multiplier " + ", ".join(f"x{k}: {p:.0f}" for k, p in zip(mults, pnls))


def c_no_same_bar(cfg, m):
    r = _mom_run(cfg, m)
    f = r.fills
    bad = f.filter(~pl.col("forced") & (pl.col("t_fill") != pl.col("t_decision") + 1)).height
    forced = f.filter(pl.col("forced"))
    return bad == 0 and r.stats["overnight_positions"] == 0, (
        f"{f.height} fills: {bad} filled other than at the next bar's open; {forced.height} forced closes at the session's last bar; "
        f"{r.stats['overnight_positions']} overnight positions")


def c_risk_limits(cfg, m):
    from tradebot.config import SimCfg
    from tradebot.sim.engine import Simulator

    class Greedy:
        name = "greedy"

        def on_bar(self, v):
            return np.where(np.isfinite(v.close()), 10 * v.equity / np.where(v.close() > 0, v.close(), 1), 0.0) * (1 if v.t % 7 else -1)

    sc = SimCfg(**cfg.sim.model_dump())
    sim = Simulator(sc, m)
    res = sim.run(Greedy(), check_every=25)
    f = res.fills.sort("t_fill")
    pos = np.zeros(m.N)
    worst_sym = worst_gross = 0.0
    neg = 0
    for t, grp in f.group_by("t_fill", maintain_order=True):
        for r in grp.iter_rows(named=True):
            pos[r["i"]] += r["qty"]
        tt = int(t[0])
        px = np.nan_to_num(m.open[tt])
        eq = res.equity[tt - 1] if tt > 0 else sc.initial_cash
        worst_sym = max(worst_sym, float(np.max(np.abs(pos) * px)) / eq)
        worst_gross = max(worst_gross, float(np.sum(np.abs(pos) * px)) / eq)
        neg += int(np.sum(pos < -1e-9)) if not sc.allow_short else 0
    # limits are enforced at decision prices; allow a small tolerance for the move to the next open
    ok = worst_sym <= sc.risk.max_position_frac * 1.05 and worst_gross <= sc.risk.max_gross_frac * 1.05 and neg == 0
    halt_detail = ""
    from tradebot.checks.golden import scenarios

    halt = [ok2 for n, ok2, _ in scenarios() if n == "daily_loss_halt"]
    ok &= bool(halt and halt[0])
    halt_detail = "daily loss stop halts and flattens (golden)" if halt and halt[0] else "daily loss stop FAILED"
    return ok, (f"orders 10x equity: max symbol exposure {worst_sym:.3f} (cap {sc.risk.max_position_frac}), max gross {worst_gross:.3f} "
                f"(cap {sc.risk.max_gross_frac}), short positions while long-only {neg}, rejections {res.stats['risk']}; {halt_detail}")


# ---------------------------------------------------------------- baselines
def c_never_trade(cfg, m):
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import NeverTrade

    r = Simulator(cfg.sim, m).run(NeverTrade())
    return r.stats["net_pnl"] == 0.0 and r.fills.height == 0, f"net PnL {r.stats['net_pnl']!r}, fills {r.fills.height}"


def c_random(cfg, m, seeds: int):
    """Random entries with random direction: expected gross PnL is exactly zero on any price path,
    so mean net PnL should equal minus mean costs."""
    from tradebot.config import SimCfg
    from tradebot.sim.engine import Simulator
    from tradebot.sim.strategies import HoldingSignal, random_entries
    from tradebot.train.loop import sizing

    sc = SimCfg(**cfg.sim.model_dump())
    sc.allow_short = True
    size = sizing(cfg, m.sigma, float(np.nanmedian(m.sigma)))
    gross, costs, nets = [], [], []
    for s in range(seeds):
        e = random_entries(m.T, m.N, 0.002, 500 + s, np.isfinite(m.close))
        d = np.where(np.random.default_rng(900 + s).random((m.T, m.N)) < 0.5, -1.0, 1.0)
        r = Simulator(sc, m).run(HoldingSignal(e, cfg.train.policy.hold_minutes, size, d), check_every=25)
        c = r.stats["fees"] + r.stats["slippage"]
        nets.append(r.stats["net_pnl"])
        costs.append(c)
        gross.append(r.stats["net_pnl"] + c)
    g = np.array(gross)
    se = g.std(ddof=1) / math.sqrt(len(g))
    z = 2.576  # 99% interval: deterministic seeds, avoids a 1-in-20 false alarm on real data
    ok = abs(g.mean()) <= z * se + 1e-9
    return ok, (f"{seeds} seeds: mean net {np.mean(nets):.2f}, mean costs {np.mean(costs):.2f}, mean gross {g.mean():.2f} "
                f"(99% CI ±{z * se:.2f} around 0)")


def c_positive_control(cfg, summary: dict | None):
    if summary is None:
        return True, "skipped"
    ok = summary["auc_mean"] > 0.505 and summary["net_pnl"] > 0 and summary.get("beats_baselines", False)
    return ok, (f"planted edges recovered: AUC {summary['auc_mean']:.4f}, IC {summary['ic_mean']:.4f}, net PnL {summary['net_pnl']:.2f}, "
                f"beats baselines {summary.get('beats_baselines')}")


# ---------------------------------------------------------------- niche 1: end-of-day ETF momentum
def c_eod_truncation(cfg, cuts: int):
    from tradebot.niches.eod import truncation_probe

    bad = truncation_probe(cfg, cuts)
    return not bad, f"{cuts} sessions recomputed from minutes cut at the 15:30 decision" + (f"; DIFFERENCES {bad[:5]}" if bad else "; no feature changed")


def c_eod_execution(cfg):
    from tradebot.features.build import arrays_from_store
    from tradebot.niches.eod import eod_dataset, execution_audit, policies, simulate
    from tradebot.train.loop import all_sessions

    ss = all_sessions(cfg)
    start = ss[max(0, len(ss) - 64)]
    rows = eod_dataset(cfg).filter(pl.col("session") >= start)
    m = arrays_from_store(cfg, [], start=start, symbols=sorted(rows["symbol"].unique().to_list()))
    d, short = policies(rows, None, 1.0, 0, 0)["rule_long_short"]
    a = execution_audit(cfg, m, simulate(cfg, m, rows, d, short))
    trades = int((d != 0).sum())
    ok = a["ok"] and a["entries"] >= 0.98 * trades
    return ok, (f"{trades} ETF-days: {a['entries']} entries, {a['exits']} closing-price exits, {a['delayed_entries']} fills after a no-volume 15:30 bar; "
                f"fills before 15:30 {a['fills_before_1530']}, cuts before the close {a['cuts_before_close']}, exits off the close {a['exits_off_close']}, "
                f"overnight {a['overnight']}")


def c_eod_positive_control(cfg, folds: int | None):
    from tradebot.niches.eod import run_eod

    s = run_eod(cfg, max_folds=folds, track=False)
    p = s["policies"]
    ok = (s["auc_mean"] > 0.51) and p["rule_long_short"]["net_pnl"] > p["random"]["net_pnl"] and s["model_beats_rule_and_baselines"]
    return ok, (f"planted EOD effect recovered: AUC {s['auc_mean']:.4f}; net PnL model {p['model_long_short']['net_pnl']:.0f}, "
                f"rule {p['rule_long_short']['net_pnl']:.0f}, random {p['random']['net_pnl']:.0f}")


# ---------------------------------------------------------------- repro + code
def c_determinism(cfg):
    from tradebot.train.loop import walk_forward

    a = walk_forward(cfg, baselines=False, record_trial=False, max_folds=1, track=False)
    b = walk_forward(cfg, baselines=False, record_trial=False, max_folds=1, track=False)
    return a["metrics_hash"] == b["metrics_hash"], f"run 1 {a['metrics_hash']} vs run 2 {b['metrics_hash']}"


def c_fresh_clone(cfg, synthetic: bool):
    tmp = Path(tempfile.mkdtemp(prefix="tradebot_clone_"))
    dst = tmp / "tradebot"
    subprocess.run(["git", "clone", "-q", str(ROOT), str(dst)], check=True)
    target = "synthetic-all" if synthetic else "all"
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(x for x in env.get("PATH", "").split(os.pathsep) if not x.startswith(str(ROOT)))
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    p = subprocess.run(["make", target, "READINESS_FLAGS=--quick"], cwd=dst, capture_output=True, text=True, env=env, timeout=7200)
    tail = (p.stdout + p.stderr)[-800:]
    return p.returncode == 0, f"git clone -> make {target} in {dst}: exit {p.returncode}" + ("" if p.returncode == 0 else f"\n{tail}")


def c_tests(cfg):
    cov_pkgs = ["tradebot.features", "tradebot.sim", "tradebot.train"]
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *[f"--cov={c}" for c in cov_pkgs], "--cov-report=json:.coverage.json"]
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "TRADEBOT_IN_READINESS": "1"}
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=3600)
    cov = json.loads((ROOT / ".coverage.json").read_text())["totals"]["percent_covered"] if (ROOT / ".coverage.json").exists() else 0.0
    last = [ln for ln in p.stdout.strip().splitlines() if ln.strip()][-1:] if p.stdout else []
    return p.returncode == 0 and cov >= 80.0, f"pytest exit {p.returncode} ({' '.join(last)}); coverage of features/, sim/, train/: {cov:.1f}% (need >= 80%)"


# ---------------------------------------------------------------- driver
def run_readiness(cfg, synthetic: bool = False, fresh_clone: bool = False, quick: bool = False) -> dict:
    t0 = time.time()
    checks: list[Check] = []

    def run(group, name, condition, fn):
        c = _run(Check(group, name, condition), fn)
        checks.append(c)
        print(f"[{'PASS' if c.ok else 'FAIL'}] {group:<10} {name:<24} {c.seconds:>6.1f}s  {c.detail.splitlines()[0][:150] if c.detail else ''}", flush=True)
        return c

    cuts = 60 if quick else 200
    run("Data", "Full-store validation", "0 schema errors, 0 duplicate keys, coverage thresholds met", lambda: c_validation(cfg))
    run("Data", "Snapshot integrity", "content hash of data/clean matches the manifest", lambda: c_snapshot(cfg))
    run("Data", "Features current", "feature files match their hashes and the current snapshot", lambda: c_features_current(cfg))
    run("Data", "Split continuity", "adjusted gap on each split date within normal range", lambda: c_split_continuity(cfg))
    run("Leakage", "Truncation test", f"features at ts <= T identical on data cut at T ({cuts} cuts)", lambda: c_truncation(cfg, cuts, False))
    run("Leakage", "Future-shuffle test", "shuffling everything after T changes nothing at or before T", lambda: c_truncation(cfg, cuts // 2, True))
    run("Leakage", "Canary feature", "a feature copied from the future is refused", lambda: c_canary(cfg))
    run("Leakage", "Random-label test", "shuffled labels: AUC 0.50 ± 0.02 out of sample, no profit", lambda: c_random_label(cfg, 1 if quick else 2))
    run("Leakage", "News timing", "news features recomputed by brute force match; no headline before available_at", lambda: c_news_timing(cfg, 200 if quick else 500))
    run("Leakage", "Purge gap", "no training label window overlaps a validation/test bar; tests end before the vault", lambda: c_purge(cfg))
    run("Simulator", "Golden trades", "hand-calculated scenarios match to the cent", lambda: c_golden(cfg))
    run("Simulator", "Accounting invariants", "random order streams never break cash + positions = equity", lambda: c_invariants(cfg, 200 if quick else 1000))
    m = _window(cfg, 1 if quick else 3)
    run("Simulator", "Zero-cost replay", "costs off: session-hold SPY matches SPY's own open-to-open return within 0.1%", lambda: c_zero_cost(cfg, m))
    run("Simulator", "Cost monotonicity", "raising slippage never raises PnL", lambda: c_cost_monotonic(cfg, m))
    run("Simulator", "No same-bar fills", "every fill is at a bar after its decision bar", lambda: c_no_same_bar(cfg, m))
    run("Simulator", "Risk limits", "orders built to break each limit are clipped; daily loss stop halts", lambda: c_risk_limits(cfg, m))
    run("Baselines", "Never-trade", "PnL exactly $0.00", lambda: c_never_trade(cfg, m))
    run("Baselines", "Random entries", "mean gross PnL of random-direction entries = 0 within its 99% interval", lambda: c_random(cfg, m, 12 if quick else 30))
    if synthetic:
        from tradebot.train.loop import walk_forward

        summ = {}

        def pc():
            summ["s"] = walk_forward(cfg, record_trial=False, track=False, max_folds=2 if quick else None)
            return c_positive_control(cfg, summ["s"])

        run("Baselines", "Positive control", "synthetic only: the loop recovers the planted edges and beats baselines", pc)
    run("EOD niche", "EOD truncation", "end-of-day features identical when minutes after 15:30 are removed", lambda: c_eod_truncation(cfg, 20 if quick else 50))
    run("EOD niche", "EOD execution", "entries only at the 15:30 open, exits only at the close, 2 fills per ETF-day", lambda: c_eod_execution(cfg))
    if synthetic:
        run("EOD niche", "EOD positive control", "synthetic only: planted end-of-day effect recovered; model beats rule and baselines",
            lambda: c_eod_positive_control(cfg, 2 if quick else None))
    run("Repro", "Determinism", "same config + seed -> identical metrics hash", lambda: c_determinism(cfg))
    if fresh_clone:
        run("Repro", "Fresh clone", "git clone -> make -> gate passes with no manual steps", lambda: c_fresh_clone(cfg, synthetic))
    else:
        checks.append(Check("Repro", "Fresh clone", "git clone -> make -> gate passes", ok=True, skipped=True, detail="not requested (run `make readiness-full`)"))
    if os.environ.get("TRADEBOT_IN_READINESS"):
        checks.append(Check("Code", "Test suite", "skipped inside nested run", ok=True, skipped=True))
    else:
        run("Code", "Test suite", "all tests green; >= 80% coverage on features/, sim/, train/", lambda: c_tests(cfg))
    passed = all(c.ok for c in checks)
    return _write_report(cfg, checks, passed, synthetic, time.time() - t0)


def _write_report(cfg, checks: list[Check], passed: bool, synthetic: bool, seconds: float) -> dict:
    from tradebot.data.store import current_snapshot_hash
    from tradebot.train.loop import _git_commit

    out_dir = Path(cfg.data.paths.root).parent if not synthetic else ROOT
    name = "readiness_report_synthetic" if synthetic else "readiness_report"
    snap = current_snapshot_hash(cfg.data.paths.clean)
    lines = [
        f"# Readiness report{' (SYNTHETIC MARKET)' if synthetic else ''}",
        "",
        f"**Result: {'PASSED - training may begin' if passed else 'FAILED - do not train'}**",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} ({seconds / 60:.1f} min)",
        f"- Data snapshot: `{snap}`",
        f"- Git commit: `{_git_commit()}`",
        f"- Config fingerprint: `{cfg.fingerprint()}`",
        "- Known bias: survivorship (single stocks are today's large caps)",
        "",
        "| Group | Check | Pass condition | Result | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in checks:
        res = "SKIP" if c.skipped else ("PASS" if c.ok else "**FAIL**")
        det = c.detail.splitlines()[0].replace("|", "/")[:300] if c.detail else ""
        lines.append(f"| {c.group} | {c.name} | {c.condition} | {res} | {det} |")
    lines += ["", "Manual item: spot-check 20 random daily closes against an independent source (Phase 1 acceptance).", ""]
    md = out_dir / f"{name}.md"
    md.write_text("\n".join(lines))
    js = {"passed": passed, "snapshot": snap, "checks": [c.__dict__ for c in checks], "report_path": str(md)}
    (out_dir / f"{name}.json").write_text(json.dumps(js, indent=1, default=str))
    return js


_ = timedelta
