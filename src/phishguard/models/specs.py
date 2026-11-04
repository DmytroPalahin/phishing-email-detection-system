"""Hyper-parameter specifications of every model family (validated, YAML-friendly)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModelName = Literal["logreg", "lightgbm", "naive_bayes", "ensemble"]


class LogRegSpec(BaseModel):
    """Word + character TF-IDF with L2-regularised logistic regression.

    Character n-grams make the model robust to obfuscation (``p@yp4l``) and to
    unseen inflections. That matters for French and other morphologically rich languages.
    """

    C: float = Field(default=8.0, gt=0)
    word_max_features: int = 200_000
    word_ngram_max: int = Field(default=2, ge=1, le=3)
    char_max_features: int = 300_000
    char_ngram_min: int = 3
    char_ngram_max: int = 5
    min_df: int = 3
    max_iter: int = 2_000


class LightGBMSpec(BaseModel):
    """Gradient-boosted trees on word TF-IDF + dense engineered features."""

    n_estimators: int = 600
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 20
    colsample_bytree: float = 0.3
    subsample: float = 0.8
    reg_lambda: float = 1.0
    word_max_features: int = 30_000
    min_df: int = 3


class NaiveBayesSpec(BaseModel):
    """Complement Naive Bayes on word TF-IDF: the classic spam-filter baseline."""

    alpha: float = 0.1
    max_features: int = 100_000
    min_df: int = 3


class EnsembleSpec(BaseModel):
    """Soft-voting ensemble of already-trained members (weights are normalised)."""

    members: dict[str, float] = Field(
        default_factory=lambda: {"logreg": 0.5, "lightgbm": 0.4, "naive_bayes": 0.1}
    )


class ModelSpecs(BaseModel):
    """All model families' hyper-parameters."""

    logreg: LogRegSpec = Field(default_factory=LogRegSpec)
    lightgbm: LightGBMSpec = Field(default_factory=LightGBMSpec)
    naive_bayes: NaiveBayesSpec = Field(default_factory=NaiveBayesSpec)
    ensemble: EnsembleSpec = Field(default_factory=EnsembleSpec)
