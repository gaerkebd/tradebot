# tradebot - run `make help`
SHELL := /bin/bash
VENV ?= .venv
PY := $(VENV)/bin/python
TB := $(PY) -m tradebot
READINESS_FLAGS ?=
export MLFLOW_DISABLE_AGENT_HINT=1
export MLFLOW_ALLOW_FILE_STORE=true

.PHONY: help install test ingest clean-data label label-dry features update backtest train eod readiness readiness-full all \
        synthetic-ingest synthetic-clean synthetic-label synthetic-features synthetic-backtest synthetic-train synthetic-eod synthetic-readiness synthetic-all \
        agreement status

help:
	@echo "Real data (needs ALPACA_API_KEY/ALPACA_SECRET_KEY, ANTHROPIC_API_KEY in .env):"
	@echo "  make install        create .venv and install"
	@echo "  make ingest         download bars, corporate actions, news (resumable)"
	@echo "  make clean-data     validate raw -> clean store + snapshot"
	@echo "  make label-dry      estimate news labeling cost"
	@echo "  make label          label headlines with Claude Haiku (Batch API)"
	@echo "  make features       build point-in-time features + labels"
	@echo "  make update         ingest + clean-data + label + features (daily)"
	@echo "  make readiness      run the training-readiness gate"
	@echo "  make train          walk-forward LightGBM (only after the gate passes)"
	@echo "  make eod            niche 1: end-of-day ETF momentum walk-forward + report"
	@echo "  make all            everything above, in order"
	@echo "Offline: make synthetic-all  (same pipeline on a synthetic market, no keys needed)"

$(PY):
	@command -v uv >/dev/null 2>&1 && uv venv -q $(VENV) || python3 -m venv $(VENV)
	@command -v uv >/dev/null 2>&1 && VIRTUAL_ENV=$(VENV) uv pip install -q -e ".[dev]" || $(VENV)/bin/pip install -q -e ".[dev]"

install: $(PY)

test: $(PY)
	$(PY) -m pytest -q

ingest: $(PY)
	$(TB) ingest -v
clean-data: $(PY)
	$(TB) clean
label-dry: $(PY)
	$(TB) label --dry-run
label: $(PY)
	$(TB) label
features: $(PY)
	$(TB) features -v
update: ingest clean-data label features
backtest: $(PY)
	$(TB) backtest
train: $(PY)
	$(TB) train
eod: $(PY)
	$(TB) eod
readiness: $(PY)
	$(TB) readiness $(READINESS_FLAGS)
readiness-full: $(PY)
	$(TB) readiness --fresh-clone $(READINESS_FLAGS)
agreement: $(PY)
	$(TB) agreement --labeler ollama --sample 500
status: $(PY)
	$(TB) status
all: ingest clean-data label features readiness

synthetic-ingest: $(PY)
	$(TB) ingest --synthetic
synthetic-clean: $(PY)
	$(TB) clean --synthetic
synthetic-label: $(PY)
	$(TB) label --synthetic
synthetic-features: $(PY)
	$(TB) features --synthetic
synthetic-backtest: $(PY)
	$(TB) backtest --synthetic
synthetic-train: $(PY)
	$(TB) train --synthetic
synthetic-eod: $(PY)
	$(TB) eod --synthetic
synthetic-readiness: $(PY)
	$(TB) readiness --synthetic $(READINESS_FLAGS)
synthetic-all: synthetic-ingest synthetic-clean synthetic-label synthetic-features synthetic-readiness
