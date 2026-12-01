# tradebot

Systematic intraday trading research stack, MVP: a **data engine**, a **point-in-time feature
pipeline**, an **event-driven simulator**, a **walk-forward training loop**, and a
**training-readiness gate** that must pass before any serious model training.

## Quick start

```bash
make install                 # .venv + dependencies (uses uv if present)
make synthetic-all           # whole pipeline + gate on an offline synthetic market (no keys)

cp .env.example .env         # add Alpaca + Anthropic keys
make ingest                  # ~2,400 symbol-months of 1-min bars + news, resumable (est. 1-2 h at 180 calls/min)
make clean-data              # validate -> clean store + snapshot
make label-dry               # estimated Claude Haiku cost for the news backfill
make label                   # label headlines (Batch API, capped by news.max_spend_usd)
make features                # point-in-time features + labels
make readiness               # the gate; writes readiness_report.md
make train                   # walk-forward LightGBM, only after the gate passes
```

Daily: `make update` (same code path as the backfill; finished months are skipped).

## Layout

```
config/          universe.yaml, data.yaml, sim.yaml, train.yaml
src/tradebot/
  data/          calendar, sources (alpaca, synthetic), ingest, validate, store, corporate (splits)
  llm/           news labelers: Claude Haiku batch, Ollama, synthetic oracle
  features/      panel, registry (+ leakage probe), groups (feature set v0), labels, build
  sim/           costs, portfolio (accounting identity), engine (event loop), strategies, env (Gymnasium)
  risk/          hard limits
  train/         purged walk-forward splits, LightGBM loop, baselines, metrics (deflated Sharpe)
  checks/        golden simulator scenarios, readiness gate
tests/           pytest + Hypothesis
```

## Rules the code enforces

- **Point in time.** A bar's timestamp is its start; anything computed from it is usable at
  ts + 1 minute. Every feature group is probed: computed on full data and on data cut at random
  times T (and with everything after T shuffled). Any change at or before T is refused.
- **Fills.** Decisions at a bar's close fill at the *next* bar's open, capped at 5% of that bar's
  volume, with half-spread + square-root impact slippage, SEC fee and FINRA TAF on sells.
- **No overnight risk.** Forced flat 5 minutes before the close; anything left is closed at the
  last bar's close and flagged.
- **Risk layer wins.** Per-symbol cap (20% of equity), gross cap (100%), daily loss stop (2%),
  long-only by default.
- **Splits.** Prices are forward-adjusted (never rewritten with future splits); the simulator
  trades raw prices.
- **Honest evaluation.** 24/3/3-month walk-forward with a 1-session embargo; the last 12 months
  are a vault used once. Every run is logged (MLflow + `runs/trials.jsonl`), and the trial count
  feeds the deflated Sharpe ratio. A model only counts if it beats never-trade, random entries
  (same trade count) and momentum after costs.

## Known limits (MVP)

- Survivorship bias: single stocks are today's large caps. Reports label it.
- Earnings-day flag is not implemented yet (needs an earnings calendar source).
- Missing minutes are filled from the past (last close, zero volume).
- The synthetic market contains two planted edges (momentum, post-news drift) so the gate can
  prove the loop finds real signal. Real markets are much harder.
