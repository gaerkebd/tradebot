"""Turn headlines into numeric features with an LLM.

Default: Claude Haiku 5.5 through the Message Batches API (50% off), forced tool use so every
answer is schema-valid JSON. Fallback: a local Ollama model with JSON-schema output.
Labels are incremental: only (id, symbol) pairs without a label for this model + prompt
version are sent, and a spend estimate is checked against `news.max_spend_usd` first.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic import ValidationError

from tradebot.data.schema import LABEL_COLUMNS, conform, empty
from tradebot.data.store import write_parquet_atomic
from tradebot.llm.schemas import LABEL_JSON_SCHEMA, SYSTEM_PROMPT_V1, HeadlineLabel

log = logging.getLogger("tradebot.llm")

# Claude Haiku 5.5 Batch API, prompts <= 100K tokens (USD per 1M tokens). Check the pricing page.
HAIKU_BATCH_IN, HAIKU_BATCH_OUT = 0.05, 0.25
EST_OUT_TOKENS = 60


def _user_text(row: dict) -> str:
    summ = (row.get("summary") or "").strip()
    return f"Ticker: {row['symbol']}\nHeadline: {row['headline']}" + (f"\nSummary: {summ[:600]}" if summ else "")


def estimate_cost_usd(news: pl.DataFrame) -> float:
    chars = sum(len(_user_text(r)) for r in news.iter_rows(named=True)) + news.height * len(SYSTEM_PROMPT_V1)
    tokens_in = chars / 4.0 + news.height * 150  # tool schema overhead
    return tokens_in / 1e6 * HAIKU_BATCH_IN + news.height * EST_OUT_TOKENS / 1e6 * HAIKU_BATCH_OUT


@dataclass
class LabelResult:
    labels: pl.DataFrame
    failed: int
    cost_usd: float


def _parse(payload: dict) -> HeadlineLabel | None:
    try:
        return HeadlineLabel(**payload)
    except (ValidationError, TypeError):
        return None


class HaikuBatchLabeler:
    def __init__(self, model: str, prompt_version: str, client=None, poll_seconds: float = 30.0):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.prompt_version, self.poll = client, model, prompt_version, poll_seconds

    def _request(self, custom_id: str, row: dict) -> dict:
        return {
            "custom_id": custom_id,
            "params": {
                "model": self.model,
                "max_tokens": 200,
                "system": [{"type": "text", "text": SYSTEM_PROMPT_V1, "cache_control": {"type": "ephemeral"}}],
                "tools": [{"name": "record_label", "description": "Record the label.", "input_schema": LABEL_JSON_SCHEMA}],
                "tool_choice": {"type": "tool", "name": "record_label"},
                "messages": [{"role": "user", "content": _user_text(row)}],
            },
        }

    def label(self, news: pl.DataFrame, chunk: int = 50_000) -> LabelResult:
        rows = list(news.iter_rows(named=True))
        out, failed, cost = [], 0, 0.0
        for i in range(0, len(rows), chunk):
            part = rows[i : i + chunk]
            ids = {f"{r['id']}-{r['symbol']}": r for r in part}
            batch = self.client.messages.batches.create(requests=[self._request(k, r) for k, r in ids.items()])
            log.info("submitted batch %s (%d headlines)", batch.id, len(part))
            while batch.processing_status != "ended":
                time.sleep(self.poll)
                batch = self.client.messages.batches.retrieve(batch.id)
            for res in self.client.messages.batches.results(batch.id):
                r = ids.get(res.custom_id)
                if r is None or res.result.type != "succeeded":
                    failed += 1
                    continue
                msg = res.result.message
                usage = getattr(msg, "usage", None)
                if usage is not None:
                    cost += (getattr(usage, "input_tokens", 0) or 0) / 1e6 * HAIKU_BATCH_IN
                    cost += (getattr(usage, "output_tokens", 0) or 0) / 1e6 * HAIKU_BATCH_OUT
                tool = next((b for b in msg.content if getattr(b, "type", "") == "tool_use"), None)
                lab = _parse(tool.input) if tool is not None else None
                if lab is None:
                    failed += 1
                    continue
                out.append({"id": r["id"], "symbol": r["symbol"], **lab.model_dump(), "model": self.model, "prompt_version": self.prompt_version})
        return LabelResult(_frame(out), failed, round(cost, 6))


class OllamaLabeler:
    def __init__(self, model: str, prompt_version: str, client=None, host: str | None = None):
        if client is None:
            import ollama

            client = ollama.Client(host=host) if host else ollama.Client()
        self.client, self.model, self.prompt_version = client, model, prompt_version

    def label(self, news: pl.DataFrame) -> LabelResult:
        out, failed = [], 0
        for r in news.iter_rows(named=True):
            resp = self.client.chat(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT_V1}, {"role": "user", "content": _user_text(r)}],
                format=LABEL_JSON_SCHEMA,
                options={"temperature": 0},
                think=False,
            )
            content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
            try:
                lab = _parse(json.loads(content))
            except json.JSONDecodeError:
                lab = None
            if lab is None:
                failed += 1
                continue
            out.append({"id": r["id"], "symbol": r["symbol"], **lab.model_dump(), "model": f"ollama:{self.model}", "prompt_version": self.prompt_version})
        return LabelResult(_frame(out), failed, 0.0)


class SyntheticLabeler:
    """Reads the ground-truth tone planted in synthetic headlines. Offline tests only."""

    model, prompt_version = "synthetic-oracle", "v1"

    def label(self, news: pl.DataFrame) -> LabelResult:
        from tradebot.data.sources.synthetic import tone_from_headline

        out = []
        for r in news.iter_rows(named=True):
            t = tone_from_headline(r["headline"]) or 0.0
            out.append({"id": r["id"], "symbol": r["symbol"], "sentiment": t, "event_type": "other", "relevance": 1.0, "model": self.model, "prompt_version": self.prompt_version})
        return LabelResult(_frame(out), 0, 0.0)


def _frame(rows: list[dict]) -> pl.DataFrame:
    cols = {**LABEL_COLUMNS, "symbol": pl.String}
    return conform(pl.DataFrame(rows), cols) if rows else empty(cols)


def label_store(cfg, labeler, dry_run: bool = False) -> dict:
    """Label every unlabeled headline in data/clean/news.parquet and append to news_labels.parquet."""
    clean = Path(cfg.data.paths.clean)
    news_path, lab_path = clean / "news.parquet", clean / "news_labels.parquet"
    if not news_path.exists():
        return {"labeled": 0, "note": "no news in clean store"}
    news = pl.read_parquet(news_path)
    existing = pl.read_parquet(lab_path) if lab_path.exists() else _frame([])
    mine = existing.filter((pl.col("model") == labeler.model) & (pl.col("prompt_version") == labeler.prompt_version))
    todo = news.join(mine.select("id", "symbol"), on=["id", "symbol"], how="anti")
    est = estimate_cost_usd(todo) if isinstance(labeler, HaikuBatchLabeler) else 0.0
    info = {"to_label": todo.height, "estimated_cost_usd": round(est, 2), "model": labeler.model}
    if dry_run or todo.height == 0:
        return info
    if est > cfg.data.news.max_spend_usd:
        raise RuntimeError(f"estimated ${est:.2f} exceeds news.max_spend_usd=${cfg.data.news.max_spend_usd}")
    res = labeler.label(todo)
    merged = pl.concat([existing, res.labels], how="vertical").unique(subset=["id", "symbol", "model", "prompt_version"], keep="last")
    write_parquet_atomic(merged.sort("id", "symbol"), lab_path)
    info.update(labeled=res.labels.height, failed=res.failed, cost_usd=res.cost_usd)
    return info


def agreement(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    """Compare two label sets on shared (id, symbol): sign agreement and sentiment correlation."""
    j = a.join(b, on=["id", "symbol"], suffix="_b")
    if j.height < 3:
        return {"n": j.height}
    sign = ((j["sentiment"].sign() == j["sentiment_b"].sign()).mean())
    corr = j.select(pl.corr("sentiment", "sentiment_b")).item()
    evt = (j["event_type"] == j["event_type_b"]).mean()
    return {"n": j.height, "sign_agreement": round(float(sign), 3), "sentiment_corr": round(float(corr), 3), "event_type_agreement": round(float(evt), 3)}
