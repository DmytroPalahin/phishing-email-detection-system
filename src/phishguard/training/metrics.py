"""Evaluation metrics, operating-point selection and calibration.

Accuracy is close to meaningless here: it hides the trade-off between missed
attacks and blocked business mail. We report:

* **ranking quality**: ROC-AUC and average precision (PR-AUC);
* **operating points**: recall / FPR / precision at thresholds chosen for a
  false-positive budget;
* **calibration**: Brier score and expected calibration error (ECE). Calibration
  matters because the score is shown to analysts as a probability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from phishguard.domain import Thresholds


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold whose false-positive rate on negatives is ``<= max_fpr``.

    Emails are flagged when ``score > threshold`` (strict). Strictness keeps the
    guarantee exact even when scores saturate at 1.0.

    Args:
        y_true: Binary labels.
        scores: Phishing probabilities.
        max_fpr: False-positive budget, e.g. ``0.005`` for 0.5 %.

    Returns:
        A threshold in ``[0, 1]``.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    neg = np.sort(scores[y_true == 0])
    if neg.size == 0:
        return 0.5
    allowed = min(int(np.floor(max_fpr * neg.size)), neg.size - 1)
    # At most `allowed` negatives lie strictly above the (allowed+1)-th highest one.
    return float(np.clip(neg[neg.size - allowed - 1], 0.0, 1.0))


def select_thresholds(
    y_true: np.ndarray, scores: np.ndarray, phishing_max_fpr: float, suspicious_max_fpr: float
) -> Thresholds:
    """Two operating points from two false-positive budgets."""
    phishing = threshold_at_fpr(y_true, scores, phishing_max_fpr)
    suspicious = min(threshold_at_fpr(y_true, scores, suspicious_max_fpr), phishing)
    return Thresholds(suspicious=round(suspicious, 6), phishing=round(phishing, 6))


def operating_point(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Confusion counts and rates at one threshold."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) > threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    pos, neg = tp + fn, tn + fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / pos if pos else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    both = pos > 0 and neg > 0
    return {
        "threshold": round(float(threshold), 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": _r(precision),
        "recall": _r(recall),
        "f1": _r(f1),
        "fpr": _r(fp / neg if neg else None),
        "accuracy": _r((tp + tn) / max(pos + neg, 1)),
        "mcc": _r(float(matthews_corrcoef(y_true, pred)) if both else None),
    }


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-width bins: ``Σ_b |B_b|/n · |acc(B_b) - conf(B_b)|``."""
    y_true, scores = np.asarray(y_true, dtype=float), np.asarray(scores, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - scores[mask].mean())
    return float(ece)


def evaluate_scores(
    y_true: np.ndarray, scores: np.ndarray, thresholds: Thresholds
) -> dict[str, Any]:
    """Complete evaluation of a score vector against labels."""
    y_true, scores = np.asarray(y_true).astype(int), np.asarray(scores, dtype=float)
    both = len(np.unique(y_true)) == 2
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    return {
        "n": int(y_true.size),
        "positives": int(y_true.sum()),
        "roc_auc": _r(float(roc_auc_score(y_true, scores)) if both else None),
        "average_precision": _r(float(average_precision_score(y_true, scores)) if both else None),
        "brier": _r(float(brier_score_loss(y_true, scores)) if both else None),
        "log_loss": _r(float(log_loss(y_true, clipped, labels=[0, 1]))),
        "ece": _r(expected_calibration_error(y_true, scores)),
        "at_phishing": operating_point(y_true, scores, thresholds.phishing),
        "at_suspicious": operating_point(y_true, scores, thresholds.suspicious),
        "at_0.5": operating_point(y_true, scores, 0.5),
    }


def selection_value(metrics: dict[str, Any], metric: str) -> float:
    """Scalar used to rank candidate models on the validation split."""
    if metric == "recall_at_phishing":
        value = metrics["at_phishing"]["recall"]
    else:
        value = metrics.get(metric)
    return float(value) if value is not None else float("-inf")


def _r(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)
