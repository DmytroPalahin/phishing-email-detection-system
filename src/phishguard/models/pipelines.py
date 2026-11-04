"""Model pipelines.

Every model is a scikit-learn :class:`~sklearn.pipeline.Pipeline` with the same
shape::

    Pipeline([
        ("prepare", EmailPreprocessor()),        # stateless: raw email → text + features
        ("model",   Pipeline([
            ("features", ColumnTransformer(...)),  # learned: TF-IDF vocabularies, scaler
            ("clf",      <classifier>),
        ])),
    ])

The ``prepare`` step is split from the learned part so the trainer can run the
(expensive, stateless) preprocessing **once** and fit several candidate models
on its output. Only the champion is then re-assembled into the full pipeline
and saved as a single artifact.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishguard.features.extractor import NUMERIC_FEATURES, EmailPreprocessor
from phishguard.models._lightgbm import LGBMClassifier
from phishguard.models.specs import LightGBMSpec, LogRegSpec, ModelSpecs, NaiveBayesSpec

CHAR_WINDOW = 3_000
# float32 halves the memory of TF-IDF matrices (typed as Any: sklearn hints say float64 only).
FLOAT32: Any = np.float32


def char_window(text: str) -> str:
    """Bound character n-gram cost: the first 3k chars carry the phishing payload."""
    return text[:CHAR_WINDOW]


def build_logreg(spec: LogRegSpec, seed: int = 42) -> Pipeline:
    """TF-IDF (word 1..n-grams + char_wb n-grams) + scaled features → LogisticRegression."""
    features = ColumnTransformer(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, spec.word_ngram_max),
                    min_df=spec.min_df,
                    max_df=0.9,
                    max_features=spec.word_max_features,
                    sublinear_tf=True,
                    dtype=FLOAT32,
                ),
                "text",
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(spec.char_ngram_min, spec.char_ngram_max),
                    min_df=spec.min_df,
                    max_features=spec.char_max_features,
                    sublinear_tf=True,
                    preprocessor=char_window,
                    dtype=FLOAT32,
                ),
                "text",
            ),
            ("meta", StandardScaler(), list(NUMERIC_FEATURES)),
        ],
        sparse_threshold=1.0,
    )
    clf = LogisticRegression(
        C=spec.C,
        solver="liblinear",
        class_weight="balanced",
        max_iter=spec.max_iter,
        random_state=seed,
    )
    return Pipeline([("features", features), ("clf", clf)])


def build_lightgbm(spec: LightGBMSpec, seed: int = 42) -> Pipeline:
    """Word TF-IDF + raw engineered features → LightGBM."""
    features = ColumnTransformer(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=spec.min_df,
                    max_df=0.9,
                    max_features=spec.word_max_features,
                    sublinear_tf=True,
                    dtype=FLOAT32,
                ),
                "text",
            ),
            ("meta", "passthrough", list(NUMERIC_FEATURES)),
        ],
        sparse_threshold=1.0,
    )
    clf = LGBMClassifier(
        n_estimators=spec.n_estimators,
        learning_rate=spec.learning_rate,
        num_leaves=spec.num_leaves,
        min_child_samples=spec.min_child_samples,
        colsample_bytree=spec.colsample_bytree,
        subsample=spec.subsample,
        subsample_freq=1,
        reg_lambda=spec.reg_lambda,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("features", features), ("clf", clf)])


def build_naive_bayes(spec: NaiveBayesSpec, seed: int = 42) -> Pipeline:  # noqa: ARG001
    """Word TF-IDF → Complement Naive Bayes (non-negative inputs only)."""
    features = ColumnTransformer(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=spec.min_df,
                    max_df=0.9,
                    max_features=spec.max_features,
                    sublinear_tf=True,
                    dtype=FLOAT32,
                ),
                "text",
            )
        ]
    )
    return Pipeline([("features", features), ("clf", ComplementNB(alpha=spec.alpha))])


def build_model(name: str, specs: ModelSpecs, seed: int = 42) -> Pipeline:
    """Build an unfitted *learned* pipeline (everything after ``prepare``)."""
    builders = {
        "logreg": lambda: build_logreg(specs.logreg, seed),
        "lightgbm": lambda: build_lightgbm(specs.lightgbm, seed),
        "naive_bayes": lambda: build_naive_bayes(specs.naive_bayes, seed),
    }
    if name not in builders:
        msg = f"Unknown model '{name}'. Choose from {sorted(builders)} or 'ensemble'."
        raise ValueError(msg)
    return builders[name]()


def assemble(model: BaseEstimator, *, max_chars: int = 20_000) -> Pipeline:
    """Prefix a fitted learned model with the stateless preprocessing step."""
    return Pipeline([("prepare", EmailPreprocessor(max_chars=max_chars)), ("model", model)])


class PrefitSoftVoting(ClassifierMixin, BaseEstimator):
    """Weighted average of the probabilities of already-fitted classifiers.

    Unlike :class:`sklearn.ensemble.VotingClassifier`, members are not re-fitted,
    so the trainer reuses the candidates it has already trained.
    """

    def __init__(self, members: Mapping[str, Any], weights: Mapping[str, float]) -> None:
        self.members = members
        self.weights = weights

    def fit(self, X: Any, y: Any) -> PrefitSoftVoting:  # noqa: ARG002
        """Members are pre-fitted; only record the classes."""
        self.classes_ = np.array([0, 1])
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    @property
    def normalized_weights(self) -> dict[str, float]:
        """Weights restricted to available members, summing to 1."""
        w = {k: v for k, v in self.weights.items() if k in self.members and v > 0}
        total = sum(w.values()) or 1.0
        return {k: v / total for k, v in w.items()}

    def predict_proba(self, X: Any) -> np.ndarray:
        """Weighted mean of member probabilities."""
        proba = sum(
            w * self.members[name].predict_proba(X) for name, w in self.normalized_weights.items()
        )
        return np.asarray(proba)

    def predict(self, X: Any) -> np.ndarray:
        """Class with the highest averaged probability."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
