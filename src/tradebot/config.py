"""Typed configuration loaded from config/*.yaml. Every run saves the resolved config."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


class Paths(BaseModel):
    root: str = "data"
    raw: str = "data/raw"
    clean: str = "data/clean"
    features: str = "data/features"
    snapshots: str = "data/snapshots"
    news: str = "data/news"

    def resolve(self, base: Path) -> "Paths":
        return Paths(**{k: str((base / v).resolve()) for k, v in self.model_dump().items()})


class Validation(BaseModel):
    min_coverage_etf: float = 0.99
    min_coverage_stock: float = 0.97
    jump_flag_pct: float = 0.10


class NewsCfg(BaseModel):
    available_lag_seconds: int = 60
    labeler: str = "haiku"
    haiku_model: str = "claude-haiku-5-5"
    ollama_model: str = "qwen3:8b"
    prompt_version: str = "v1"
    max_spend_usd: float = 20.0


class SplitEvent(BaseModel):
    symbol: str
    date: str
    ratio: float


class SyntheticCfg(BaseModel):
    start: str = "2022-01-03"
    end: str = "2025-12-31"
    symbols: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "AAPL"])
    seed: int = 7
    missing_minute_rate: float = 0.002
    split: SplitEvent | None = None


class DataCfg(BaseModel):
    start: str
    end: str | None = None
    daily_start: str = "2016-01-01"
    feed: str = "sip"
    regular_hours_only: bool = True
    rate_limit_per_min: int = 180
    max_retries: int = 6
    paths: Paths = Paths()
    validation: Validation = Validation()
    news: NewsCfg = NewsCfg()
    synthetic: SyntheticCfg = SyntheticCfg()


class Universe(BaseModel):
    market_proxies: list[str]
    etfs: list[str]
    stocks: dict[str, str]

    @property
    def symbols(self) -> list[str]:
        return list(dict.fromkeys(self.etfs + list(self.stocks)))

    def is_etf(self, symbol: str) -> bool:
        return symbol in self.etfs

    def sector_of(self, symbol: str) -> str | None:
        return self.stocks.get(symbol)


class Costs(BaseModel):
    half_spread_bps_etf: float = 0.5
    half_spread_bps_stock: float = 1.0
    impact_coef: float = 0.1
    participation_cap: float = 0.05
    sec_fee_per_million: float = 27.80
    taf_per_share: float = 0.000166
    taf_max_per_trade: float = 8.30
    commission_per_share: float = 0.0
    slippage_multiplier: float = 1.0


class Risk(BaseModel):
    max_position_frac: float = 0.20
    max_gross_frac: float = 1.0
    daily_loss_limit_frac: float = 0.02
    flatten_minutes_before_close: int = 5


class SimCfg(BaseModel):
    initial_cash: float = 25_000
    allow_short: bool = False
    fractional_shares: bool = False
    costs: Costs = Costs()
    risk: Risk = Risk()


class LabelCfg(BaseModel):
    horizon_minutes: int = 15
    cost_bps: float = 3.0
    barrier_k: float = 1.5


class SplitCfg(BaseModel):
    train_months: int = 24
    val_months: int = 3
    test_months: int = 3
    step_months: int = 3
    embargo_sessions: int = 1
    vault_months: int = 12


class PolicyCfg(BaseModel):
    entry_edge_bps: float = 2.0
    target_vol_frac: float = 0.10
    hold_minutes: int = 15


class BaselineCfg(BaseModel):
    random_seeds: int = 20
    momentum_threshold: float = 0.002


class TrackingCfg(BaseModel):
    mlflow_uri: str = "runs/mlruns"
    trials_ledger: str = "runs/trials.jsonl"


class EodCfg(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "IWM", "DIA"])
    decision_bars_before_close: int = 31
    position_frac: float = 0.20
    entry_edge_bps: float = 1.0
    cost_bps: float = 1.5
    random_seeds: int = 10
    lgbm: dict[str, Any] = Field(default_factory=dict)


class TrainCfg(BaseModel):
    seed: int = 42
    feature_version: str = "v0"
    sample_stride_minutes: int = 5
    label: LabelCfg = LabelCfg()
    splits: SplitCfg = SplitCfg()
    policy: PolicyCfg = PolicyCfg()
    baselines: BaselineCfg = BaselineCfg()
    lgbm: dict[str, Any] = Field(default_factory=dict)
    tracking: TrackingCfg = TrackingCfg()
    eod: EodCfg = EodCfg()


class Config(BaseModel):
    data: DataCfg
    universe: Universe
    sim: SimCfg
    train: TrainCfg

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _load(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(config_dir: Path | str | None = None, base: Path | str | None = None) -> Config:
    """Load all YAML files. Relative data paths resolve against `base` (default: repo root)."""
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    base_path = Path(base) if base else ROOT
    data = DataCfg(**_load(cdir / "data.yaml"))
    data.paths = data.paths.resolve(base_path)
    cfg = Config(
        data=data,
        universe=Universe(**_load(cdir / "universe.yaml")),
        sim=SimCfg(**_load(cdir / "sim.yaml")),
        train=TrainCfg(**_load(cdir / "train.yaml")),
    )
    cfg.train.tracking = TrackingCfg(
        mlflow_uri=str((base_path / cfg.train.tracking.mlflow_uri).resolve()),
        trials_ledger=str((base_path / cfg.train.tracking.trials_ledger).resolve()),
    )
    return cfg
