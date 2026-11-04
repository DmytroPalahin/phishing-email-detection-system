"""Training configuration: one YAML file fully describes one experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from phishguard.models.specs import ModelName, ModelSpecs


class SplitConfig(BaseModel):
    """Hold-out sizes (fractions of the whole dataset)."""

    test_size: float = Field(default=0.2, gt=0, lt=0.5)
    val_size: float = Field(default=0.1, gt=0, lt=0.5)


class ThresholdConfig(BaseModel):
    """Operating points, chosen on the validation split.

    In email security a false positive (a blocked invoice from a real
    supplier) is expensive, so thresholds are set by a **false-positive budget**
    on legitimate mail rather than by maximising F1.
    """

    phishing_max_fpr: float = Field(default=0.005, gt=0, lt=1)
    suspicious_max_fpr: float = Field(default=0.03, gt=0, lt=1)

    @model_validator(mode="after")
    def _ordered(self) -> ThresholdConfig:
        if self.suspicious_max_fpr < self.phishing_max_fpr:
            msg = "suspicious_max_fpr must be >= phishing_max_fpr"
            raise ValueError(msg)
        return self


class CrossCorpusConfig(BaseModel):
    """Leave-one-source-out evaluation (generalisation to unseen corpora)."""

    enabled: bool = True
    model: ModelName = "logreg"


class SemanticConfig(BaseModel):
    """Semantic index and campaign discovery built from the training split."""

    enabled: bool = True
    encoder: Literal["lsa", "sbert"] = "lsa"
    n_components: int = 256
    max_features: int = 50_000
    sbert_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    n_campaigns: int = 12


class TrackingConfig(BaseModel):
    """Optional MLflow experiment tracking (``uv sync --extra tracking``)."""

    mlflow: bool = False
    experiment: str = "phishguard"
    tracking_uri: str | None = None


class TrainConfig(BaseModel):
    """Everything needed to reproduce a training run."""

    dataset: Path = Path("data/processed/emails.parquet")
    output_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    seed: int = 42
    max_chars: int = 20_000
    n_jobs: int = -1
    candidates: list[ModelName] = Field(
        default_factory=lambda: ["logreg", "lightgbm", "naive_bayes", "ensemble"]
    )
    selection_metric: Literal["recall_at_phishing", "average_precision", "roc_auc"] = (
        "recall_at_phishing"
    )
    split: SplitConfig = Field(default_factory=SplitConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    models: ModelSpecs = Field(default_factory=ModelSpecs)
    cross_corpus: CrossCorpusConfig = Field(default_factory=CrossCorpusConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load and validate a YAML config."""
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(data)
