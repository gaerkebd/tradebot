# tradebot: paper trading on real market data

This repo is **step 2 of 3**:

| # | Project | Job |
|---|---|---|
| 1 | separate research repo | pull years of history, train models/networks |
| **2** | **this repo** | **paper-trade on live market data, zero risk, record everything, feed a training queue** |
| 3 | future live bot | combine 1's models with the experience 2 collected, trade real money |

There is no historical backfill, no heavy model research, and no live-money code here. A guard test
fails the build if any code imports a broker/trading client or an order endpoint: the only "broker"
is a local simulated account.

## What it does, each trading day

```
Alpaca bars (1 request/min, all symbols) ─┐
                                          ├─> point-in-time features ─> strategies ─> risk layer ─> paper accounts
raw news headlines ───────────────────────┘                                    │
                                                                               v
                       journal.sqlite  (bars, decisions + the features seen, orders/fills, equity every minute)
                                                                               │  after the close
                                                                               v
        reconcile bars -> dataset rows (features + forward labels) -> trades -> Parquet -> training queue
```

- **Many strategies at once, each with its own paper account** (`config/paper.yaml`): a do-nothing
  control, SPY buy-and-hold, end-of-day ETF momentum, intraday momentum, and any model the pipeline
  trains. They share the same data and cost model, so the comparison is fair.
- **Honest fills.** A decision at the close of minute *t* fills at the **open of minute t+1**, capped at 5% of
  that bar's volume, with half-spread + impact slippage and SEC/FINRA fees. Everything is flat 5 minutes
  before the close (the EOD strategy holds to the closing print). Nothing is held overnight. Risk limits
  (20% per symbol, 100% gross, 2% daily loss stop, long-only) always win.
- **Everything is recorded.** Every bar, every decision with the exact features that produced it, every
  order and how it filled, equity per strategy per minute, raw news. A crash loses at most the minute in
  progress; a restart resumes every account from its saved state. A late start marks the missed minutes
  but never trades in the past.
- **Training queue from its own data.** After each finalized session the labeled rows are added to
  the dataset. Once `pipeline.min_sessions` sessions exist (default 20) and every 5 new sessions after
  that, a training job is queued. `tradebot run` executes it after the close: LightGBM on a chronological
  split (train | embargo | validation | embargo | holdout), scored against simple baselines. The model is
  registered as a *candidate* and automatically **paper-traded as its own strategy**, so it earns a real
  track record before anything else is done with it.

## Quick start

```bash
make install
make replay        # offline demo on a synthetic market, no keys (writes data_synth/)
make report

cp .env.example .env    # add your Alpaca keys (data only)
make doctor             # checks keys, feed, calendar
make run                # leave running: waits for the open, trades, finalizes, trains, repeats
```

Commands: `doctor`, `run [--once]`, `replay`, `finalize`, `train`, `models`, `report`, `export`, `status`
(`python -m tradebot <command>`; add `--synthetic` to look at the offline data).

## Running it every day

- **Long-running:** `make run` in `tmux`/`screen` (it sleeps through nights, weekends and holidays).
- **Scheduled:** run `make run-once` shortly before the open (e.g. cron at 08:30 ET Mon-Fri). It exits
  after the session if the next open is more than 14 hours away, so holidays are harmless.
- **WSL2 caveat:** the process dies when WSL shuts down. Keep a terminal open, or use Windows Task
  Scheduler to start `wsl -d Ubuntu -- bash -lc "cd ~/ml-projects/tradebot && make run-once"`, and keep the PC awake during
  market hours (9:30-16:00 ET).
- **Free data plan:** live data is the real-time **IEX** feed (a few percent of total volume). Prices track
  the consolidated tape closely, but volume is small, so `iex_volume_multiplier` (default 30, an assumption)
  scales it for the fill cap and impact. With a paid SIP plan set `feed: sip` and the multiplier is ignored.

## Where the data lives (`data/paper/`, git-ignored)

| Path | Contents |
|---|---|
| `journal.sqlite` | the live record: `bars`, `news`, `decisions`, `orders`, `equity`, `account_state`, `sessions`, `training_jobs`, `models` |
| `parquet/{bars,orders,decisions,equity,trades,news}/session=YYYY-MM-DD.parquet` | per-session exports |
| `parquet/dataset/session=...parquet`, `_manifest.json` | training rows: ~28 point-in-time features + forward labels for every symbol-minute, stamped with a feature/label version hash |
| `models/<id>/` | `model.txt` + `meta.json` (features, sessions used, holdout metrics, feature gain) |
| `reports/` | markdown performance reports |
| `exports/<timestamp>/` | handoff bundles |

`trades.parquet` is the "experience" table for step 3: every paper round trip with the features seen at
entry and the realized net P&L.

**Handoff:** `make export` writes one folder with `dataset.parquet`, `trades.parquet`, the raw experience
tables, the models and a `manifest.json` (counts, session list, version hash, sha256 per file) for the research repo
and the live bot to consume. Feature code, not this README, defines the columns: if the feature code or label
settings change, old dataset rows are ignored by the pipeline until you re-run `tradebot finalize --all`.

## Layout

```
config/            paper.yaml (feed, strategies, pipeline), sim.yaml (costs, risk), universe.yaml
src/tradebot/
  data/            calendar, sources (alpaca data-only, synthetic), splits, net helpers, parquet
  features/        panel, registry (+ leakage probe), groups (feature set v1), labels, compute
  paper/           runner (the loop), account (fills/marks/risk), strategies, journal, finalize, reports, pollers
  sim/, risk/      cost model, portfolio accounting identity, hard limits
  pipeline/        dataset, train, queue, registry, export
tests/             pytest + Hypothesis; includes a fake exchange + fake clock for the live loop
```

## Rules the code enforces

- **Point in time.** A bar's timestamp is its start; anything computed from it is usable at ts + 1 minute.
  Every feature group is probed (truncate the future, shuffle the future); a group that changes a past
  value is refused. A test proves per-minute live features equal the nightly batch features.
- **Splits.** Prices are forward-adjusted for features and never rewritten with future splits; accounts trade raw prices.
- **No look-ahead in training.** Labels never cross a session boundary; validation and holdout come
  strictly after training data, separated by embargo sessions.
- **Accounting identity.** Equity is checked against cash + realized + unrealized - fees every minute.

## Known limits

- Paper fills are optimistic in ways a live bot will not be: instant execution at the next open, no queue
  position, no halts. Costs are conservative-ish but still a model.
- IEX volume is scaled by an assumed multiplier (see above).
- Early results are noise. Twenty sessions of one strategy can look great or terrible by luck; the report
  prints Sharpe only as context. Judge strategies over months, and across the cost-stress you apply later.
- Single stocks in `universe.yaml` are today's large caps (survivorship bias); ETFs carry little of it.
- Short selling is off by default (`sim.yaml: allow_short`); a margin account would be needed to test it live.
- Earnings-day flags and news-derived features are not implemented. Raw headlines are stored for later.
