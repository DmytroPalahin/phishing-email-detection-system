"""End-to-end training: split → prepare once → fit candidates → select → evaluate → ship.

Model selection uses the **validation** split only. The test split is touched
exactly once per candidate, to report unbiased metrics. Thresholds are also
fitted on validation, then frozen into the model card.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel

from phishguard import __version__
from phishguard.domain import Email
from phishguard.features.extractor import EmailPreprocessor
from phishguard.models.detector import ModelCard, PhishingDetector, runtime_environment
from phishguard.models.pipelines import PrefitSoftVoting, assemble, build_model
from phishguard.training.config import TrainConfig
from phishguard.training.metrics import evaluate_scores, select_thresholds, selection_value
from phishguard.training.splits import leave_one_source_out, stratified_split

log = logging.getLogger(__name__)


class CandidateResult(BaseModel):
    """Validation and test results of one candidate model."""

    name: str
    fit_seconds: float
    selection_value: float
    thresholds: dict[str, float]
    validation: dict[str, Any]
    test: dict[str, Any]
    test_by_source: dict[str, dict[str, Any]]


class TrainingResult(BaseModel):
    """Summary returned by :func:`train` (and written to ``reports/metrics.json``)."""

    champion: str
    artifact_dir: str
    index_dir: str | None
    dataset_rows: dict[str, int]
    leaderboard: list[CandidateResult]
    cross_corpus: dict[str, Any] | None = None
    campaigns: list[dict[str, Any]] | None = None
    latency_ms: dict[str, float]
    created_at: datetime


def train(config: TrainConfig, frame: pd.DataFrame | None = None) -> TrainingResult:
    """Run a full training job.

    Args:
        config: The experiment configuration.
        frame: Optional in-memory dataset (canonical schema). Read from
            ``config.dataset`` when omitted.

    Returns:
        A :class:`TrainingResult`; artifacts and reports are written to disk.
    """
    t0 = time.perf_counter()
    df = frame.copy() if frame is not None else pd.read_parquet(config.dataset)
    df = df.reset_index(drop=True)
    df["html"] = ""
    train_df, val_df, test_df = stratified_split(df, config.split, config.seed)
    log.info("split: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    prep = EmailPreprocessor(max_chars=config.max_chars, n_jobs=config.n_jobs)
    prepared = prep.transform(df)
    log.info("preprocessed %d emails in %.1fs", len(df), time.perf_counter() - t0)
    p_train, p_val, p_test = (prepared.loc[d.index] for d in (train_df, val_df, test_df))
    y_train, y_val = (d["label"].to_numpy() for d in (train_df, val_df))

    fitted: dict[str, Any] = {}
    results: list[CandidateResult] = []
    test_scores = pd.DataFrame(test_df.loc[:, ["id", "source", "label"]]).copy()
    for name in [c for c in config.candidates if c != "ensemble"]:
        start = time.perf_counter()
        model = build_model(name, config.models, config.seed).fit(p_train, y_train)
        fitted[name] = model
        results.append(
            _evaluate(
                name, model, time.perf_counter() - start, config, p_val, y_val, p_test, test_df
            )
        )
        test_scores[f"score_{name}"] = model.predict_proba(p_test)[:, 1]
        log.info(
            "%s: %s=%.4f (%.1fs)",
            name,
            config.selection_metric,
            results[-1].selection_value,
            results[-1].fit_seconds,
        )

    if "ensemble" in config.candidates and len(fitted) >= 2:
        ens = PrefitSoftVoting(fitted, config.models.ensemble.members).fit(None, None)
        fitted["ensemble"] = ens
        results.append(_evaluate("ensemble", ens, 0.0, config, p_val, y_val, p_test, test_df))
        test_scores["score_ensemble"] = ens.predict_proba(p_test)[:, 1]

    results.sort(
        key=lambda r: (r.selection_value, r.validation.get("average_precision") or 0), reverse=True
    )
    champion = results[0]
    log.info("champion: %s", champion.name)

    pipeline = assemble(fitted[champion.name], max_chars=config.max_chars)
    card = ModelCard(
        name=f"phishguard-{champion.name}",
        model_type=champion.name,
        version=f"{__version__}+{datetime.now(UTC):%Y%m%d%H%M}",
        thresholds=select_thresholds(
            y_val, fitted[champion.name].predict_proba(p_val)[:, 1],
            config.thresholds.phishing_max_fpr, config.thresholds.suspicious_max_fpr,
        ),
        metrics=champion.test,
        validation_metrics=champion.validation,
        dataset=_dataset_summary(df, train_df, val_df, test_df, config),
        training_config=json.loads(config.model_dump_json()),
        environment=runtime_environment(),
    )  # fmt: skip
    detector = PhishingDetector(pipeline, card)
    card.latency_ms = measure_latency(detector, test_df)
    artifact_dir = detector.save(config.output_dir / "champion")

    cross = run_cross_corpus(config, df, prepared) if config.cross_corpus.enabled else None
    index_dir, campaigns = (
        build_semantic_assets(config, train_df, p_train)
        if config.semantic.enabled
        else (None, None)
    )

    result = TrainingResult(
        champion=champion.name,
        artifact_dir=str(artifact_dir),
        index_dir=str(index_dir) if index_dir else None,
        dataset_rows={"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        leaderboard=results,
        cross_corpus=cross,
        campaigns=campaigns,
        latency_ms=card.latency_ms,
        created_at=datetime.now(UTC),
    )
    write_reports(config.reports_dir, result, test_scores)
    if config.tracking.mlflow:
        from phishguard.training.tracking import log_to_mlflow  # noqa: PLC0415

        log_to_mlflow(config, result)
    log.info("training finished in %.1fs", time.perf_counter() - t0)
    return result


def _evaluate(
    name: str,
    model: Any,
    fit_seconds: float,
    config: TrainConfig,
    p_val: pd.DataFrame,
    y_val: np.ndarray,
    p_test: pd.DataFrame,
    test_df: pd.DataFrame,
) -> CandidateResult:
    s_val = model.predict_proba(p_val)[:, 1]
    thresholds = select_thresholds(
        y_val, s_val, config.thresholds.phishing_max_fpr, config.thresholds.suspicious_max_fpr
    )
    val_metrics = evaluate_scores(y_val, s_val, thresholds)
    s_test = model.predict_proba(p_test)[:, 1]
    y_test = test_df["label"].to_numpy()
    by_source = {
        str(src): evaluate_scores(y_test[mask], s_test[mask], thresholds)
        for src in sorted(test_df["source"].unique())
        if (mask := (test_df["source"] == src).to_numpy()).any()
    }
    return CandidateResult(
        name=name,
        fit_seconds=round(fit_seconds, 2),
        selection_value=selection_value(val_metrics, config.selection_metric),
        thresholds=thresholds.model_dump(),
        validation=val_metrics,
        test=evaluate_scores(y_test, s_test, thresholds),
        test_by_source=by_source,
    )


def run_cross_corpus(
    config: TrainConfig, df: pd.DataFrame, prepared: pd.DataFrame
) -> dict[str, Any]:
    """Leave-one-source-out: train on all corpora but one, test on the held-out one."""
    out: dict[str, Any] = {"model": config.cross_corpus.model, "folds": {}}
    for source, train_idx, test_idx in leave_one_source_out(df):
        sub = df.loc[train_idx]
        if sub["label"].nunique() < 2:
            out["folds"][source] = {"skipped": "remaining corpora contain a single class"}
            continue
        tr, va, _ = stratified_split(sub, config.split, config.seed)
        start = time.perf_counter()
        model = build_model(config.cross_corpus.model, config.models, config.seed)
        model.fit(prepared.loc[tr.index], tr["label"].to_numpy())
        thresholds = select_thresholds(
            va["label"].to_numpy(),
            model.predict_proba(prepared.loc[va.index])[:, 1],
            config.thresholds.phishing_max_fpr,
            config.thresholds.suspicious_max_fpr,
        )
        scores = model.predict_proba(prepared.loc[test_idx])[:, 1]
        out["folds"][source] = {
            **evaluate_scores(df.loc[test_idx, "label"].to_numpy(), scores, thresholds),
            "fit_seconds": round(time.perf_counter() - start, 1),
        }
        log.info("cross-corpus held-out=%s done", source)
    return out


def build_semantic_assets(
    config: TrainConfig, train_df: pd.DataFrame, p_train: pd.DataFrame
) -> tuple[Path, list[dict[str, Any]]]:
    """Build the semantic index (train split) and discover phishing campaigns."""
    from phishguard.semantic import SemanticIndex, discover_campaigns  # noqa: PLC0415
    from phishguard.semantic.encoders import LsaEncoder  # noqa: PLC0415

    if config.semantic.encoder == "sbert":
        from phishguard.semantic.sbert import SentenceTransformerEncoder  # noqa: PLC0415

        encoder: Any = SentenceTransformerEncoder(config.semantic.sbert_model)
    else:
        encoder = LsaEncoder(
            config.semantic.n_components, config.semantic.max_features, seed=config.seed
        )
    texts = p_train["text"].tolist()
    index = SemanticIndex.build(encoder, texts, train_df)
    index_dir = index.save(config.output_dir / "index")

    phish = (train_df["label"] == 1).to_numpy()
    campaigns = discover_campaigns(
        [t for t, m in zip(texts, phish, strict=True) if m],
        train_df.loc[phish, "subject"].fillna("").tolist(),
        encoder,
        n_clusters=config.semantic.n_campaigns,
        seed=config.seed,
    )
    return index_dir, [c.model_dump() for c in campaigns]


def measure_latency(
    detector: PhishingDetector, test_df: pd.DataFrame, n: int = 200
) -> dict[str, float]:
    """Single-email end-to-end latency (parse-free: preprocessing + scoring + explanation)."""
    sample = test_df.head(n)
    timings = []
    for subject, body, sender in zip(
        sample["subject"], sample["body"], sample["sender"], strict=True
    ):
        email = Email(
            subject=str(subject or ""), body=str(body or ""), sender=str(sender or "") or None
        )
        start = time.perf_counter()
        detector.predict(email, explain=True)
        timings.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(timings) if timings else np.zeros(1)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


def _dataset_summary(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: TrainConfig,
) -> dict[str, Any]:
    by_source: dict[str, dict[str, int]] = {}
    counts = cast(dict[Any, int], df.groupby(["source", "label"]).size().to_dict())
    for key, count in counts.items():
        source, label = cast(tuple[Any, Any], key)
        entry = by_source.setdefault(str(source), {"legitimate": 0, "malicious": 0})
        entry["malicious" if int(label) else "legitimate"] = int(count)
    return {
        "path": str(config.dataset),
        "rows": len(df),
        "fingerprint": _fingerprint(df["id"].astype(str).tolist()),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "by_source": by_source,
    }


def _fingerprint(ids: list[str]) -> str:
    """Order-independent digest of the dataset's email ids."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def write_reports(reports_dir: Path, result: TrainingResult, test_scores: pd.DataFrame) -> None:
    """Persist metrics JSON, a Markdown leaderboard and test-set scores."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(result.model_dump_json(indent=2))
    test_scores.to_parquet(reports_dir / "test_scores.parquet", index=False)

    lines = [
        "# Leaderboard",
        "",
        "Selected on the validation split. Metrics on the held-out test split.",
        "",
        "| Model | ROC-AUC | PR-AUC | Recall @ phishing thr. | FPR @ phishing thr. | "
        "Recall @ suspicious thr. | FPR @ suspicious thr. | Brier | Fit (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result.leaderboard:
        t = r.test
        mark = " 🏆" if r.name == result.champion else ""
        lines.append(
            f"| {r.name}{mark} | {t['roc_auc']:.4f} | {t['average_precision']:.4f} | "
            f"{t['at_phishing']['recall']:.4f} | {t['at_phishing']['fpr']:.4f} | "
            f"{t['at_suspicious']['recall']:.4f} | {t['at_suspicious']['fpr']:.4f} | "
            f"{t['brier']:.4f} | {r.fit_seconds:.1f} |"
        )
    if result.cross_corpus:
        lines += [
            "",
            f"## Cross-corpus (leave-one-source-out, model: {result.cross_corpus['model']})",
            "",
            "| Held-out corpus | n | ROC-AUC | Recall @ phishing thr. | FPR @ phishing thr. |",
            "|---|---|---|---|---|",
        ]
        for src, m in result.cross_corpus["folds"].items():
            if "skipped" in m:
                lines.append(f"| {src} | - | skipped: {m['skipped']} | | |")
                continue
            auc = "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.4f}"
            rec = m["at_phishing"]["recall"]
            fpr = m["at_phishing"]["fpr"]
            lines.append(
                f"| {src} | {m['n']} | {auc} | {'n/a' if rec is None else f'{rec:.4f}'} | "
                f"{'n/a' if fpr is None else f'{fpr:.4f}'} |"
            )
    (reports_dir / "leaderboard.md").write_text("\n".join(lines) + "\n")
