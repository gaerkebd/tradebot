"""Typed configuration loaded from config/*.yaml."""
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
    """Everything the paper trader writes lives under `root`."""

    root: str = "data/paper"

    @property
    def base(self) -> Path:
        return Path(self.root)

    @property
    def db(self) -> Path:
        return self.base / "journal.sqlite"

    @property
    def parquet(self) -> Path:
        return self.base / "parquet"

    @property
    def dataset(self) -> Path:
        return self.parquet / "dataset"

    @property
    def models(self) -> Path:
        return self.base / "models"

    @property
    def reports(self) -> Path:
        return self.base / "reports"

    @property
    def exports(self) -> Path:
        return self.base / "exports"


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


class StrategyCfg(BaseModel):
    name: str
    kind: str  # never_trade | session_hold | eod_momentum | intraday_momentum | model
    initial_cash: float | None = None  # default: sim.initial_cash
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineCfg(BaseModel):
    horizon_minutes: int = 15
    cost_bps: float = 3.0
    barrier_k: float = 1.5
    sample_stride_minutes: int = 5
    min_sessions: int = 20  # finalized sessions needed before the first training job is queued
    retrain_every_sessions: int = 5
    valid_sessions: int = 4  # early-stopping slice and holdout slice (each)
    embargo_sessions: int = 1
    entry_edge_bps: float = 2.0  # holdout policy: act when predicted net edge beats this
    auto_shadow: bool = True  # paper-trade the newest candidate models automatically
    max_shadow_models: int = 2
    seed: int = 42
    lgbm: dict[str, Any] = Field(default_factory=dict)


class PaperCfg(BaseModel):
    feed: str = "iex"  # iex = real time on the free plan; sip needs a paid plan for live data
    poll_delay_seconds: float = 6.0  # wait after a minute closes before asking for its bar
    warmup_sessions: int = 12  # recent sessions loaded at start so features have history
    iex_volume_multiplier: float = 30.0  # IEX is a few % of consolidated volume; scales it for fill caps
    capture_news: bool = True  # raw headlines only, no labeling
    reconcile: bool = True  # after the close, re-fetch the session's bars and overwrite late/missing ones
    symbols: list[str] | None = None  # default: universe
    feature_version: str = "v1"
    strategies: list[StrategyCfg] = Field(default_factory=list)
    pipeline: PipelineCfg = PipelineCfg()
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


class Config(BaseModel):
    paper: PaperCfg
    universe: Universe
    sim: SimCfg
    paths: Paths = Paths()
    synthetic_mode: bool = False

    @property
    def symbols(self) -> list[str]:
        if self.synthetic_mode:
            return self.paper.synthetic.symbols
        return self.paper.symbols or self.universe.symbols

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _load(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(config_dir: Path | str | None = None, base: Path | str | None = None, synthetic: bool = False) -> Config:
    """Load all YAML files. The data root resolves against `base` (default: repo root)."""
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    base_path = Path(base) if base else ROOT
    paper = PaperCfg(**_load(cdir / "paper.yaml"))
    root = "data_synth/paper" if synthetic else "data/paper"
    return Config(
        paper=paper,
        universe=Universe(**_load(cdir / "universe.yaml")),
        sim=SimCfg(**_load(cdir / "sim.yaml")),
        paths=Paths(root=str((base_path / root).resolve())),
        synthetic_mode=synthetic,
    )
