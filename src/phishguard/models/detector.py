"""The deployable detector: one versioned, checksum-verified artifact.

An artifact directory contains::

    model.joblib       # the full scikit-learn pipeline (prepare → features → clf)
    model_card.json    # metadata: metrics, thresholds, data fingerprint, SHA-256

Security: ``joblib``/pickle files execute code when loaded. Load artifacts
only from trusted locations. :meth:`PhishingDetector.load` verifies the SHA-256
recorded in the model card. For tamper resistance, also *pin* the expected
digest out-of-band (``PHISHGUARD_MODEL_SHA256``). See ``docs/adr/0004``.
"""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from phishguard.detection.indicators import detect_indicators, rule_verdict
from phishguard.domain import Email, Prediction, Thresholds, Verdict
from phishguard.features.extractor import emails_to_frame
from phishguard.models.explain import explain_prepared

MODEL_FILE = "model.joblib"
CARD_FILE = "model_card.json"


class ArtifactIntegrityError(RuntimeError):
    """The model file does not match its recorded or pinned SHA-256 digest."""


class ModelCard(BaseModel):
    """Model card (Mitchell et al., 2019), trimmed to what operations need."""

    name: str
    model_type: str
    version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    thresholds: Thresholds
    metrics: dict[str, Any] = Field(default_factory=dict, description="Held-out test metrics.")
    validation_metrics: dict[str, Any] = Field(default_factory=dict)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    dataset: dict[str, Any] = Field(default_factory=dict)
    training_config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, str] = Field(default_factory=dict)
    artifact_sha256: str = ""
    intended_use: str = (
        "Scoring inbound email for phishing / malicious intent as one layer of a mail-security "
        "stack, with human review of 'suspicious' verdicts."
    )
    limitations: list[str] = Field(
        default_factory=lambda: [
            "Trained on public English-language corpora (1998-2008 era spam, phishing and "
            "advance-fee fraud). Modern campaigns and other languages may degrade performance.",
            "The learned model sees content only. Header and attachment signals come from rules.",
            "Scores are not a substitute for SPF/DKIM/DMARC, sandboxing or URL reputation.",
        ]
    )


class PhishingDetector:
    """Score, decide and explain.

    Args:
        pipeline: Fitted full pipeline (``prepare`` + ``model`` steps).
        card: Its model card (thresholds are read from here).
    """

    def __init__(self, pipeline: Pipeline, card: ModelCard) -> None:
        self.pipeline = pipeline
        self.card = card

    # ── Properties ────────────────────────────────────────────────────────────
    @property
    def thresholds(self) -> Thresholds:
        """Decision thresholds."""
        return self.card.thresholds

    @property
    def name(self) -> str:
        """Model name."""
        return self.card.name

    @property
    def version(self) -> str:
        """Model version."""
        return self.card.version

    # ── Inference ─────────────────────────────────────────────────────────────
    def score(self, emails: Sequence[Email]) -> np.ndarray:
        """Phishing probabilities for a batch of emails."""
        return self.pipeline.predict_proba(emails_to_frame(emails))[:, 1]

    def predict(self, email: Email, *, explain: bool = True, top_k: int = 10) -> Prediction:
        """Full analysis of one email: score, verdict, indicators and attributions."""
        prepared = self.pipeline.named_steps["prepare"].transform(emails_to_frame([email]))
        model = self.pipeline.named_steps["model"]
        score = float(model.predict_proba(prepared)[0, 1])
        contributions = explain_prepared(model, prepared, top_k) if explain else []
        return self._decide(email, score, contributions)

    def predict_many(self, emails: Sequence[Email]) -> list[Prediction]:
        """Batch analysis (vectorised scoring, no attributions)."""
        scores = self.score(emails)
        return [self._decide(e, float(s), []) for e, s in zip(emails, scores, strict=True)]

    def _decide(self, email: Email, score: float, contributions: list[Any]) -> Prediction:
        indicators = detect_indicators(email)
        model_verdict = self.thresholds.verdict(score)
        return Prediction(
            verdict=Verdict.most_severe(model_verdict, rule_verdict(indicators)),
            score=round(min(max(score, 0.0), 1.0), 6),
            model_verdict=model_verdict,
            thresholds=self.thresholds,
            indicators=indicators,
            contributions=contributions,
            transcripts=list(email.transcripts),
            model_name=self.name,
            model_version=self.version,
        )

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, directory: str | Path) -> Path:
        """Write ``model.joblib`` + ``model_card.json`` and record the digest."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / MODEL_FILE
        joblib.dump(self.pipeline, model_path, compress=3)
        self.card.artifact_sha256 = sha256_file(model_path)
        self.card.environment = self.card.environment or runtime_environment()
        (directory / CARD_FILE).write_text(self.card.model_dump_json(indent=2))
        return directory

    @classmethod
    def load(
        cls, directory: str | Path, *, expected_sha256: str | None = None, verify: bool = True
    ) -> PhishingDetector:
        """Load an artifact, verifying its integrity first.

        Args:
            directory: Artifact directory.
            expected_sha256: Digest pinned out-of-band (takes precedence over the card).
            verify: Disable only for local experimentation.

        Raises:
            FileNotFoundError: If the artifact is incomplete.
            ArtifactIntegrityError: If the digest does not match.
        """
        directory = Path(directory)
        card_path, model_path = directory / CARD_FILE, directory / MODEL_FILE
        if not card_path.exists() or not model_path.exists():
            msg = f"No model artifact in '{directory}'. Train one with `phishguard train`."
            raise FileNotFoundError(msg)
        card = ModelCard.model_validate_json(card_path.read_text())
        if verify:
            expected = expected_sha256 or card.artifact_sha256
            actual = sha256_file(model_path)
            if not expected or actual != expected:
                msg = f"SHA-256 mismatch for {model_path}: expected {expected}, got {actual}."
                raise ArtifactIntegrityError(msg)
        pipeline = joblib.load(model_path)
        detector = cls(pipeline, card)
        detector.warmup()
        return detector

    def warmup(self) -> None:
        """Run one prediction so caches are built before the first real request."""
        self.predict(Email(subject="warm-up", body="warm-up request http://example.com"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def runtime_environment() -> dict[str, str]:
    """Versions that must match between training and serving."""
    env = {"python": platform.python_version()}
    for pkg in ("phishing-email-detection-system", "scikit-learn", "lightgbm", "numpy", "pandas"):
        try:
            env[pkg] = version(pkg)
        except PackageNotFoundError:  # pragma: no cover
            env[pkg] = "unknown"
    return env
