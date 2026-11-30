"""Typed configuration loading (YAML -> pydantic) with a stable content hash for lineage."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


def _project_root() -> Path:
    """RISKPIPE_HOME if set (containers), else the source checkout, else the working directory."""
    if env := os.environ.get("RISKPIPE_HOME"):
        return Path(env)
    src_root = Path(__file__).resolve().parents[2]
    return src_root if (src_root / "config" / "config.yaml").exists() else Path.cwd()


PROJECT_ROOT = _project_root()
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


class Asset(BaseModel):
    name: str
    asset_class: str
    weight: float = Field(gt=0, le=1)


class UniverseConfig(BaseModel):
    benchmark: str
    assets: dict[str, Asset]

    @model_validator(mode="after")
    def _check(self) -> UniverseConfig:
        total = sum(a.weight for a in self.assets.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"portfolio weights must sum to 1.0 (got {total:.4f})")
        if self.benchmark not in self.assets:
            raise ValueError("benchmark must be one of the portfolio assets")
        return self

    @property
    def tickers(self) -> list[str]:
        return list(self.assets)

    @property
    def weights(self) -> dict[str, float]:
        return {t: a.weight for t, a in self.assets.items()}


class DataConfig(BaseModel):
    source: str = "yfinance"
    start: str = "2012-01-01"
    end: str | None = None
    cache_dir: str = "data/raw"
    max_retries: int = 3

    @property
    def end_date(self) -> str:
        return self.end or date.today().isoformat()


class FeatureConfig(BaseModel):
    vol_window: int = 21
    long_vol_window: int = 63
    annualization: int = 252


class RegimeConfig(BaseModel):
    n_regimes: int = 3
    candidate_k: list[int] = [2, 3, 4, 5]
    min_train_days: int = 504
    refit_every: int = 21
    random_state: int = 42
    labels: list[str]

    @model_validator(mode="after")
    def _check(self) -> RegimeConfig:
        if len(self.labels) != self.n_regimes:
            raise ValueError("need exactly one label per regime")
        return self


class RiskConfig(BaseModel):
    confidence_levels: list[float] = [0.95, 0.99]
    monte_carlo_sims: int = 50_000
    random_state: int = 7


class BacktestConfig(BaseModel):
    window: int = 500
    ewma_lambda: float = 0.94
    methods: list[str]


class StorageConfig(BaseModel):
    db_path: str = "data/riskpipe.db"
    bigquery_dataset: str | None = None


class ReportingConfig(BaseModel):
    img_dir: str = "docs/img"
    reports_dir: str = "reports"


class RagConfig(BaseModel):
    docs_dir: str = "docs/methodology"
    index_path: str = "data/rag_index.npz"
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 4


class LLMConfig(BaseModel):
    provider: str = "mock"
    model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    temperature: float = 0.2
    max_retries: int = 1
    vertex_location: str = "us-central1"
    rag: RagConfig = RagConfig()


class Config(BaseModel):
    universe: UniverseConfig
    data: DataConfig
    features: FeatureConfig
    regimes: RegimeConfig
    risk: RiskConfig
    backtest: BacktestConfig
    storage: StorageConfig
    reporting: ReportingConfig
    llm: LLMConfig

    def path(self, rel: str) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def content_hash(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Load YAML config. ``overrides`` use dotted keys, e.g. ``{"data.source": "synthetic"}``."""
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    for dotted, value in overrides.items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return Config.model_validate(raw)
