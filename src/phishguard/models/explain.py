"""Per-prediction feature attributions in log-odds space.

* Logistic regression: exact, ``x_i · w_i``.
* LightGBM: exact TreeSHAP values via LightGBM's native ``pred_contrib=True``,
  so no ``shap`` dependency is needed.
* Complement NB: ``x_i · (log P(w_i|phish) - log P(w_i|legit))``.
* Ensemble: attributions of the highest-weighted explainable member.
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from phishguard.domain import FeatureContribution
from phishguard.models._lightgbm import LGBMClassifier
from phishguard.models.pipelines import PrefitSoftVoting

_PREFIX = {"word": "word", "char": "chars", "meta": "signal"}

# ``get_feature_names_out`` rebuilds ~500k names (and sorts vocabularies) on every
# call, which made explanations ~60x slower than scoring. Cache per fitted transformer.
_NAMES: weakref.WeakKeyDictionary[Any, np.ndarray] = weakref.WeakKeyDictionary()


def feature_names(features: Any) -> np.ndarray:
    """Output feature names of a fitted ColumnTransformer, computed once."""
    names = _NAMES.get(features)
    if names is None:
        names = np.asarray(features.get_feature_names_out(), dtype=object)
        _NAMES[features] = names
    return names


def explain_prepared(
    model: Any, prepared: pd.DataFrame, top_k: int = 10
) -> list[FeatureContribution]:
    """Top-``k`` feature contributions for the first row of ``prepared``.

    Args:
        model: The learned part of a pipeline (``Pipeline`` or ``PrefitSoftVoting``).
        prepared: Output of :class:`~phishguard.features.EmailPreprocessor` (1 row).
        top_k: Number of contributions to return, by absolute weight.

    Returns:
        Contributions sorted by absolute weight; positive means "more phishing".
    """
    if isinstance(model, PrefitSoftVoting):
        for name, _ in sorted(model.normalized_weights.items(), key=lambda kv: -kv[1]):
            member = model.members[name]
            if isinstance(member, Pipeline):
                return explain_prepared(member, prepared, top_k)
        return []
    if not isinstance(model, Pipeline) or "features" not in model.named_steps:
        return []

    features, clf = model.named_steps["features"], model.named_steps["clf"]
    X = features.transform(prepared.iloc[:1])
    X = sparse.csr_matrix(X)
    names = feature_names(features)

    if isinstance(clf, LogisticRegression):
        contrib = np.asarray(X.multiply(clf.coef_[0]).todense()).ravel()
    elif isinstance(clf, LGBMClassifier):
        raw: Any = clf.predict(X, pred_contrib=True)  # CSR for sparse input
        dense = raw.toarray() if sparse.issparse(raw) else np.asarray(raw)
        contrib = dense[0, :-1]  # last column is the bias term
    elif isinstance(clf, ComplementNB):
        log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        contrib = np.asarray(X.multiply(log_ratio).todense()).ravel()
    else:
        return []

    nonzero = np.flatnonzero(contrib)
    order = nonzero[np.argsort(-np.abs(contrib[nonzero]))][:top_k]
    return [
        FeatureContribution(feature=pretty_name(str(names[i])), weight=round(float(contrib[i]), 4))
        for i in order
    ]


def pretty_name(raw: str) -> str:
    """``word__verify account`` → ``word: verify account``."""
    group, _, name = raw.partition("__")
    label = _PREFIX.get(group, group)
    if group == "char":
        name = repr(name)
    return f"{label}: {name}"
