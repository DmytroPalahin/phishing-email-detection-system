"""Speech-to-Text (STT) for the voice channel.

Phishing is not text-only. Two attack patterns need STT:

* **Voicemail phishing**: an email with an attached "voice message"
  (``.wav``/``.mp3``) that asks the victim to call back or "verify" an account.
* **Vishing**: a phone call where an impostor (bank, IT support, CEO) asks
  for one-time codes, transfers or remote access.

The transcript goes through the same text pipeline as an email body, plus
vishing-specific rules. Transcribers implement a tiny :class:`Transcriber`
protocol, so the Whisper backend can be swapped (cloud STT, a call-center
platform's transcripts, ...) without touching the detection code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from phishguard.domain import Email


class Segment(BaseModel):
    """A time-stamped piece of the transcript."""

    start: float
    end: float
    text: str


class Transcript(BaseModel):
    """STT output."""

    text: str
    language: str | None = None
    language_probability: float | None = None
    duration_s: float | None = None
    segments: list[Segment] = Field(default_factory=list)


@runtime_checkable
class Transcriber(Protocol):
    """Anything that converts audio to a :class:`Transcript`."""

    def transcribe(self, audio: str | Path | bytes) -> Transcript:
        """Transcribe an audio file path or raw audio bytes."""
        ...


def load_transcriber(
    model_size: str = "base", *, device: str = "auto", compute_type: str = "int8"
) -> Transcriber:
    """Instantiate the default (faster-whisper) transcriber.

    Raises:
        OptionalDependencyError: If the ``stt`` extra is not installed.
    """
    from phishguard.speech.whisper import FasterWhisperTranscriber  # noqa: PLC0415

    return FasterWhisperTranscriber(model_size, device=device, compute_type=compute_type)


def transcribe_attachments(email: Email, transcriber: Transcriber) -> Email:
    """Return a copy of ``email`` with audio attachments transcribed into ``transcripts``."""
    texts = [
        transcriber.transcribe(att.payload).text.strip()
        for att in email.attachments
        if att.is_audio and att.payload
    ]
    if not texts:
        return email
    return email.model_copy(update={"transcripts": [*email.transcripts, *filter(None, texts)]})
