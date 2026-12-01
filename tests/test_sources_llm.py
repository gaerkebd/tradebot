"""Alpaca / Claude / Ollama adapters against fake clients (no network)."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from tradebot.data.sources.alpaca import AlpacaSource, bars_frame_from_alpaca
from tradebot.llm.label_news import HaikuBatchLabeler, OllamaLabeler, SyntheticLabeler, agreement, estimate_cost_usd, label_store


def test_bars_frame_from_alpaca():
    idx = pd.MultiIndex.from_tuples([("AAPL", pd.Timestamp("2024-01-02 14:30", tz="UTC")), ("AAPL", pd.Timestamp("2024-01-02 14:31", tz="UTC"))], names=["symbol", "timestamp"])
    pdf = pd.DataFrame({"open": [1.0, 2], "high": [1.0, 2], "low": [1.0, 2], "close": [1.0, 2], "volume": [10.0, 20], "trade_count": [1.0, 2], "vwap": [1.0, 2]}, index=idx)
    df = bars_frame_from_alpaca(pdf, "AAPL")
    assert df.columns[:3] == ["symbol", "ts", "open"] and df.height == 2
    assert str(df["ts"].dtype) == "Datetime(time_unit='us', time_zone='UTC')"
    assert bars_frame_from_alpaca(None, "AAPL").height == 0


def _alpaca_stub():
    src = AlpacaSource.__new__(AlpacaSource)
    src.feed = "sip"
    split = SimpleNamespace(model_dump=lambda: {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1})
    rsplit = {"symbol": "X", "ex_date": "2024-01-02", "new_rate": 1, "old_rate": 10}
    div = {"symbol": "AAPL", "ex_date": "2024-02-09", "rate": 0.24}
    src.corp = SimpleNamespace(get_corporate_actions=lambda req: SimpleNamespace(data={"forward_splits": [split], "reverse_splits": [rsplit], "cash_dividends": [div]}))
    news = [{"id": 1, "headline": "h", "summary": "s", "source": "benzinga", "created_at": datetime(2024, 1, 2, 15, tzinfo=timezone.utc), "symbols": ["AAPL", "MSFT"]}]
    src.news = SimpleNamespace(get_news=lambda req: SimpleNamespace(data={"news": news}))
    return src


def test_alpaca_corporate_actions_and_news_parsing():
    src = _alpaca_stub()
    s, e = datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 12, 31, tzinfo=timezone.utc)
    sp = src.fetch_splits(["NVDA", "X"], s, e).sort("symbol")
    assert sp["ratio"].to_list() == [10.0, 0.1]
    assert src.fetch_dividends(["AAPL"], s, e)["rate"].to_list() == [0.24]
    n = src.fetch_news("AAPL", s, e)
    assert n.height == 1 and n["symbol"][0] == "AAPL"


def test_alpaca_from_env_requires_keys(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        AlpacaSource.from_env()


NEWS = pl.DataFrame({"id": [1, 2, 3], "symbol": ["AAPL", "AAPL", "MSFT"], "headline": ["beats estimates", "lawsuit filed", "new chip"], "summary": ["", "", ""]})


class FakeBatches:
    def __init__(self, payloads):
        self.payloads = payloads
        self.created = None

    def create(self, requests):
        self.created = list(requests)
        return SimpleNamespace(id="b1", processing_status="in_progress")

    def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status="ended")

    def results(self, bid):
        for req in self.created:
            cid = req["custom_id"]
            p = self.payloads.get(cid)
            if p is None:
                yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="errored"))
                continue
            msg = SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=p)], usage=SimpleNamespace(input_tokens=400, output_tokens=40))
            yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=msg))


def test_haiku_batch_labeler_parses_and_costs():
    payloads = {"1-AAPL": {"sentiment": 0.6, "event_type": "earnings", "relevance": 1.0},
                "2-AAPL": {"sentiment": -2.0, "event_type": "legal", "relevance": 1.0}}  # invalid sentiment -> failed
    fb = FakeBatches(payloads)
    lab = HaikuBatchLabeler("claude-haiku-5-5", "v1", client=SimpleNamespace(messages=SimpleNamespace(batches=fb)), poll_seconds=0)
    res = lab.label(NEWS)
    assert res.labels.height == 1 and res.failed == 2
    assert res.labels["sentiment"][0] == 0.6 and res.labels["model"][0] == "claude-haiku-5-5"
    req = fb.created[0]["params"]
    assert req["tool_choice"]["name"] == "record_label" and req["system"][0]["cache_control"]["type"] == "ephemeral"
    assert res.cost_usd == pytest.approx(2 * (400 * 0.05 + 40 * 0.25) / 1e6, rel=1e-6)  # errored requests are not billed
    assert estimate_cost_usd(NEWS) > 0


def test_ollama_labeler():
    replies = iter(['{"sentiment": 0.3, "event_type": "product", "relevance": 0.8}', "not json", '{"sentiment": 0.1, "event_type": "other", "relevance": 0.5}'])
    client = SimpleNamespace(chat=lambda **kw: {"message": {"content": next(replies)}})
    res = OllamaLabeler("qwen3:8b", "v1", client=client).label(NEWS)
    assert res.labels.height == 2 and res.failed == 1 and res.labels["model"][0] == "ollama:qwen3:8b"


def test_label_store_incremental_and_budget(tmp_path):
    from tradebot.config import load_config
    from tradebot.data.store import write_parquet_atomic

    cfg = load_config(base=tmp_path)
    news = NEWS.with_columns(pl.lit("synthetic").alias("source"), pl.lit(datetime(2024, 1, 2, tzinfo=timezone.utc)).alias("created_at"))
    news = news.with_columns(pl.col("headline") + " (tone +0.50)")
    write_parquet_atomic(news, f"{cfg.data.paths.clean}/news.parquet")
    a = label_store(cfg, SyntheticLabeler())
    assert a["labeled"] == 3
    assert label_store(cfg, SyntheticLabeler())["to_label"] == 0
    cfg.data.news.max_spend_usd = 0.0
    fake = HaikuBatchLabeler("m", "v1", client=SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches({}))))
    with pytest.raises(RuntimeError):
        label_store(cfg, fake)
    assert label_store(cfg, fake, dry_run=True)["to_label"] == 3


def test_agreement():
    a = pl.DataFrame({"id": [1, 2, 3, 4], "symbol": ["A"] * 4, "sentiment": [0.5, -0.5, 0.2, -0.1], "event_type": ["other"] * 4})
    b = a.with_columns(pl.col("sentiment") * 0.8)
    r = agreement(a, b)
    assert r["sign_agreement"] == 1.0 and r["sentiment_corr"] == pytest.approx(1.0)
