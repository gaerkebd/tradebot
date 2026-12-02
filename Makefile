# tradebot (paper trading) - run `make help`
SHELL := /bin/bash
VENV ?= .venv
PY := $(VENV)/bin/python
TB := $(PY) -m tradebot

.PHONY: help install test doctor run run-once replay replay-train finalize train models report export status

help:
	@echo "Paper trading on real market data (needs ALPACA_API_KEY/ALPACA_SECRET_KEY in .env):"
	@echo "  make install     create .venv and install"
	@echo "  make doctor      check keys, data feed, calendar, journal"
	@echo "  make run         live daemon: wait for the open, paper-trade, finalize, train. Leave it running."
	@echo "  make run-once    trade the next session, then exit (for cron / Task Scheduler)"
	@echo "  make report      performance + data inventory + models"
	@echo "  make status      data inventory and account states"
	@echo "  make train       run queued training jobs (queues one if due)"
	@echo "  make models      list trained models"
	@echo "  make export      handoff bundle (dataset, trades, models) for the research / live repos"
	@echo "Offline, no keys: make replay   (paper-trades a synthetic market; data in data_synth/)"

$(PY):
	@command -v uv >/dev/null 2>&1 && uv venv -q $(VENV) || python3 -m venv $(VENV)
	@command -v uv >/dev/null 2>&1 && VIRTUAL_ENV=$(VENV) uv pip install -q -e ".[dev]" || $(VENV)/bin/pip install -q -e ".[dev]"

install: $(PY)
test: $(PY)
	$(PY) -m pytest -q
doctor: $(PY)
	$(TB) doctor
run: $(PY)
	$(TB) run
run-once: $(PY)
	$(TB) run --once
replay: $(PY)
	$(TB) replay --start 2024-02-01 --end 2024-03-29 --no-train
replay-train: $(PY)
	$(TB) replay --start 2024-02-01 --end 2024-04-12
finalize: $(PY)
	$(TB) finalize
train: $(PY)
	$(TB) train
models: $(PY)
	$(TB) models
report: $(PY)
	$(TB) report
export: $(PY)
	$(TB) export
status: $(PY)
	$(TB) status
