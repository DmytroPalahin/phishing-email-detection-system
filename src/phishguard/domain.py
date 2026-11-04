"""Core domain model shared by ingestion, detection, the API and the CLI.

Everything that crosses a module boundary is a typed, validated pydantic model.
The raw, unstructured input (an RFC 5322 message, a CSV row, a voicemail) is
converted into an :class:`Email` exactly once, at the edge of the system.
"""

from __future__ import annotations

from email.utils import getaddresses, parseaddr
from enum import StrEnum
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".amr"})


class Severity(StrEnum):
    """How strongly an indicator suggests malicious intent."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Verdict(StrEnum):
    """Three-way decision used by downstream mail-flow actions.

    * ``legitimate``: deliver.
    * ``suspicious``: deliver with a warning banner, or route to an analyst.
    * ``phishing``: quarantine.
    """

    LEGITIMATE = "legitimate"
    SUSPICIOUS = "suspicious"
    PHISHING = "phishing"

    @property
    def rank(self) -> int:
        """Ordinal rank, so that verdicts can be combined with ``max``."""
        return _VERDICT_RANK[self]

    @classmethod
    def most_severe(cls, *verdicts: Verdict) -> Verdict:
        """Return the most severe of the given verdicts."""
        return max(verdicts, key=lambda v: v.rank)


_VERDICT_RANK = {Verdict.LEGITIMATE: 0, Verdict.SUSPICIOUS: 1, Verdict.PHISHING: 2}


class Link(BaseModel):
    """A hyperlink found in an HTML body: where it points and what the user sees."""

    model_config = ConfigDict(frozen=True)

    href: str
    text: str = ""


class Attachment(BaseModel):
    """Attachment metadata. The payload is kept in memory only for audio (STT)."""

    filename: str | None = None
    content_type: str = "application/octet-stream"
    size: int = 0
    sha256: str | None = None
    payload: bytes | None = Field(default=None, exclude=True, repr=False)

    @property
    def extension(self) -> str:
        """Lower-cased file extension including the dot, or an empty string."""
        return PurePosixPath(self.filename or "").suffix.lower()

    @property
    def is_audio(self) -> bool:
        """Whether this attachment looks like a voice message."""
        return self.content_type.startswith("audio/") or self.extension in AUDIO_EXTENSIONS


class Email(BaseModel):
    """Canonical representation of one email, whatever its original format."""

    message_id: str | None = None
    subject: str = ""
    sender: str | None = Field(default=None, description="Raw From header, e.g. 'Bob <b@x.com>'.")
    reply_to: str | None = None
    return_path: str | None = None
    recipients: list[str] = Field(default_factory=list)
    date: str | None = None
    body: str = Field(default="", description="Plain-text body (HTML is converted if needed).")
    html: str | None = None
    links: list[Link] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)
    auth_results: str | None = Field(
        default=None, description="Authentication-Results / Received-SPF header value."
    )
    transcripts: list[str] = Field(
        default_factory=list, description="Speech-to-text output of audio attachments."
    )

    # ── Derived, read-only views ───────────────────────────────────────────────
    @property
    def sender_address(self) -> str | None:
        """Bare, lower-cased sender address (``bob@example.com``)."""
        return _address(self.sender)

    @property
    def sender_display_name(self) -> str:
        """Display-name part of the From header (may be spoofed)."""
        return parseaddr(self.sender or "")[0].strip()

    @property
    def sender_domain(self) -> str | None:
        """Domain of the sender address."""
        return _domain(self.sender_address)

    @property
    def reply_to_domain(self) -> str | None:
        """Domain of the Reply-To address."""
        return _domain(_address(self.reply_to))

    @property
    def recipient_addresses(self) -> list[str]:
        """Bare recipient addresses."""
        return [addr.lower() for _, addr in getaddresses(self.recipients) if addr]

    def analysis_text(self) -> str:
        """Body text that the NLP models read: body plus any voicemail transcripts."""
        parts = [self.body, *(f"[voice message transcript] {t}" for t in self.transcripts)]
        return "\n\n".join(p for p in parts if p)


class Indicator(BaseModel):
    """A human-readable red flag, produced by the rule engine."""

    code: str = Field(examples=["LINK_TEXT_MISMATCH"])
    severity: Severity
    description: str
    evidence: list[str] = Field(default_factory=list)


class FeatureContribution(BaseModel):
    """Contribution of one model feature to the phishing score (log-odds space)."""

    feature: str
    weight: float


class SimilarEmail(BaseModel):
    """A neighbour returned by semantic search over the labelled corpus."""

    id: str
    score: float = Field(description="Cosine similarity in [-1, 1].")
    label: int
    source: str
    subject: str


class Thresholds(BaseModel):
    """Decision thresholds on the phishing score, selected on validation data."""

    suspicious: float = Field(ge=0.0, le=1.0)
    phishing: float = Field(ge=0.0, le=1.0)

    def verdict(self, score: float) -> Verdict:
        """Map a phishing score to a verdict (strictly above a threshold flags)."""
        if score > self.phishing:
            return Verdict.PHISHING
        if score > self.suspicious:
            return Verdict.SUSPICIOUS
        return Verdict.LEGITIMATE


class Prediction(BaseModel):
    """Full, explainable analysis result for one email."""

    verdict: Verdict
    score: float = Field(ge=0.0, le=1.0, description="Model probability that this is phishing.")
    model_verdict: Verdict = Field(description="Verdict from the score alone, before rules.")
    thresholds: Thresholds
    indicators: list[Indicator] = Field(default_factory=list)
    contributions: list[FeatureContribution] = Field(default_factory=list)
    similar: list[SimilarEmail] = Field(default_factory=list)
    semantic_score: float | None = Field(
        default=None, description="Similarity-weighted share of phishing among nearest neighbours."
    )
    transcripts: list[str] = Field(default_factory=list)
    model_name: str
    model_version: str


def _address(header: str | None) -> str | None:
    if not header:
        return None
    addr = parseaddr(header)[1].strip().lower()
    return addr or None


def _domain(address: str | None) -> str | None:
    if not address or "@" not in address:
        return None
    return address.rsplit("@", 1)[1].strip(">. ") or None
