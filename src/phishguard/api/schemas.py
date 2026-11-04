"""HTTP request/response schemas (the public API contract)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from phishguard.domain import Attachment, Email, Prediction, SimilarEmail


class AttachmentIn(BaseModel):
    """Attachment metadata (no content) for JSON submissions."""

    filename: str | None = None
    content_type: str = "application/octet-stream"
    size: int = Field(default=0, ge=0)


class EmailIn(BaseModel):
    """An email submitted as JSON."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "subject": "Urgent: verify your account",
                    "sender": "PayPal Security <security@paypa1-support.top>",
                    "body": "Your account will be suspended within 24 hours. "
                    "Verify your identity at http://198.51.100.7/login",
                }
            ]
        },
    )

    subject: str = Field(default="", max_length=2_000)
    body: str = Field(default="", max_length=1_000_000)
    sender: str | None = Field(default=None, max_length=1_000)
    reply_to: str | None = Field(default=None, max_length=1_000)
    html: str | None = Field(default=None, max_length=2_000_000)
    auth_results: str | None = Field(default=None, max_length=4_000)
    attachments: list[AttachmentIn] = Field(default_factory=list, max_length=100)

    def to_domain(self) -> Email:
        """Convert to the internal :class:`~phishguard.domain.Email`."""
        links = []
        body = self.body
        if self.html:
            from phishguard.ingestion.html import parse_html  # noqa: PLC0415

            html_text, links = parse_html(self.html)
            body = body or html_text
        return Email(
            subject=self.subject,
            body=body,
            sender=self.sender,
            reply_to=self.reply_to,
            html=self.html,
            links=links,
            auth_results=self.auth_results,
            attachments=[Attachment(**a.model_dump()) for a in self.attachments],
        )


class BatchIn(BaseModel):
    """Batch of emails (scored without attributions)."""

    emails: list[EmailIn] = Field(min_length=1)


class BatchOut(BaseModel):
    """Batch predictions, in input order."""

    predictions: list[Prediction]


class SearchIn(BaseModel):
    """Free-text semantic search query."""

    text: str = Field(min_length=3, max_length=100_000)
    k: int = Field(default=5, ge=1, le=50)


class SearchOut(BaseModel):
    """Nearest neighbours, most similar first."""

    results: list[SimilarEmail]


class Health(BaseModel):
    """Liveness / readiness payload."""

    status: str
    model: str | None = None
    model_version: str | None = None
    semantic_index: bool = False
    speech_to_text: bool = False
