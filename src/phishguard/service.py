"""Application service: the one entry point that the API, CLI and UI share.

It composes the independent building blocks:

    ingestion → [speech-to-text] → detector (model + rules) → [semantic search]

Optional components (semantic index, transcriber) degrade gracefully. When
one is missing, the corresponding fields are empty and the rest still works.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel

from phishguard.domain import Email, Prediction, SimilarEmail
from phishguard.ingestion.mime import parse_email
from phishguard.models.detector import PhishingDetector
from phishguard.semantic.index import SemanticIndex
from phishguard.settings import Settings
from phishguard.speech.transcriber import Transcriber, Transcript, transcribe_attachments
from phishguard.text.normalize import normalize_text

log = logging.getLogger(__name__)


class CallAnalysis(BaseModel):
    """Result of analysing a voice message or call recording."""

    transcript: Transcript
    prediction: Prediction


class FeatureUnavailableError(RuntimeError):
    """An optional component (index, transcriber) is not configured."""


class AnalysisService:
    """Facade over detector, semantic index and transcriber.

    Args:
        detector: The loaded model artifact.
        index: Optional semantic index for nearest-neighbour evidence.
        transcriber: Optional speech-to-text backend.
        similar_k: Neighbours to return per email.
    """

    def __init__(
        self,
        detector: PhishingDetector,
        index: SemanticIndex | None = None,
        transcriber: Transcriber | None = None,
        similar_k: int = 5,
    ) -> None:
        self.detector = detector
        self.index = index
        self.transcriber = transcriber
        self.similar_k = similar_k

    @classmethod
    def from_settings(cls, settings: Settings) -> AnalysisService:
        """Load every configured component. Only the detector is mandatory."""
        detector = PhishingDetector.load(settings.model_dir, expected_sha256=settings.model_sha256)
        index = None
        if settings.index_dir and Path(settings.index_dir, "index.json").exists():
            index = SemanticIndex.load(settings.index_dir)
            log.info("semantic index loaded: %d emails", len(index))
        transcriber = None
        if settings.stt_enabled:
            from phishguard.speech.transcriber import load_transcriber  # noqa: PLC0415

            transcriber = load_transcriber(
                settings.stt_model,
                device=settings.stt_device,
                compute_type=settings.stt_compute_type,
            )
        return cls(detector, index, transcriber, settings.similar_k)

    # ── Use cases ─────────────────────────────────────────────────────────────
    def analyze(self, email: Email, *, explain: bool = True, similar: bool = True) -> Prediction:
        """Analyse one email end-to-end."""
        if self.transcriber is not None:
            email = transcribe_attachments(email, self.transcriber)
        prediction = self.detector.predict(email, explain=explain)
        if similar and self.index is not None and self.similar_k:
            neighbours = self.index.search(_query_text(email), k=self.similar_k)
            prediction.similar = neighbours
            prediction.semantic_score = SemanticIndex.knn_score(neighbours)
        return prediction

    def analyze_raw(self, raw: bytes, *, explain: bool = True, similar: bool = True) -> Prediction:
        """Analyse a raw RFC 5322 message (``.eml`` content)."""
        return self.analyze(
            parse_email(raw, keep_audio=self.transcriber is not None),
            explain=explain,
            similar=similar,
        )

    def analyze_many(self, emails: list[Email]) -> list[Prediction]:
        """Vectorised batch analysis (no attributions, no neighbours)."""
        return self.detector.predict_many(emails)

    def analyze_audio(self, audio: bytes) -> CallAnalysis:
        """Transcribe a voice message / call and analyse it for vishing."""
        if self.transcriber is None:
            msg = (
                "Speech-to-text is disabled. "
                "Set PHISHGUARD_STT_ENABLED=true (needs the 'stt' extra)."
            )
            raise FeatureUnavailableError(msg)
        transcript = self.transcriber.transcribe(audio)
        email = Email(subject="[voice message]", transcripts=[transcript.text])
        return CallAnalysis(transcript=transcript, prediction=self.analyze(email))

    def search(self, text: str, k: int = 5) -> list[SimilarEmail]:
        """Semantic search for emails similar to free text."""
        if self.index is None:
            msg = "No semantic index loaded. Train with `semantic.enabled: true`."
            raise FeatureUnavailableError(msg)
        return self.index.search(normalize_text(text), k=k)


def _query_text(email: Email) -> str:
    return normalize_text(f"{email.subject}\n{email.analysis_text()}")
