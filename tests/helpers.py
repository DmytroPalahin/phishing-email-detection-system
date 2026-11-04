"""Test helpers (importable from any test module)."""

from __future__ import annotations

import io
import math
import struct
import wave
from email.message import EmailMessage
from pathlib import Path

from phishguard.speech import Transcript
from phishguard.training import TrainConfig

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def small_config(tmp: Path) -> TrainConfig:
    """Tiny, fast configuration for tests."""
    return TrainConfig.model_validate(
        {
            "output_dir": tmp / "models",
            "reports_dir": tmp / "reports",
            "n_jobs": 1,
            "candidates": ["logreg", "lightgbm", "naive_bayes", "ensemble"],
            "models": {
                "logreg": {"min_df": 1, "word_max_features": 5_000, "char_max_features": 5_000},
                "lightgbm": {"n_estimators": 25, "min_df": 1, "min_child_samples": 5},
                "naive_bayes": {"min_df": 1},
            },
            "cross_corpus": {"enabled": True},
            "semantic": {"n_components": 16, "n_campaigns": 3},
        }
    )


class FakeTranscriber:
    """Deterministic stand-in for Whisper."""

    def __init__(
        self, text: str = "This is your bank. Please read me the verification code we just sent."
    ) -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, audio: object) -> Transcript:
        self.calls += 1
        return Transcript(text=self.text, language="en", duration_s=3.2)


def wav_bytes(seconds: float = 0.2, rate: int = 8_000) -> bytes:
    """A short sine-wave WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(8_000 * math.sin(2 * math.pi * 440 * i / rate)))
            for i in range(int(seconds * rate))
        )
        w.writeframes(frames)
    return buf.getvalue()


def build_eml(
    *,
    subject: str = "Hello",
    sender: str = "Alice <alice@example.com>",
    text: str | None = "Plain body",
    html: str | None = None,
    attachments: list[tuple[str, str, bytes]] | None = None,
    headers: dict[str, str] | None = None,
) -> bytes:
    """Build a realistic MIME message."""
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = "bob@example.org"
    msg["Subject"] = subject
    msg["Message-ID"] = "<test@example.com>"
    for k, v in (headers or {}).items():
        msg[k] = v
    if text is not None:
        msg.set_content(text)
    if html is not None:
        if text is None:
            msg.set_content(html, subtype="html")
        else:
            msg.add_alternative(html, subtype="html")
    for filename, ctype, payload in attachments or []:
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(payload, maintype=maintype, subtype=subtype, filename=filename)
    return msg.as_bytes()
