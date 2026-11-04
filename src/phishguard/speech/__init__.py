"""Speech-to-Text for voicemail phishing and vishing analysis."""

from phishguard.speech.transcriber import (
    Segment,
    Transcriber,
    Transcript,
    load_transcriber,
    transcribe_attachments,
)

__all__ = ["Segment", "Transcriber", "Transcript", "load_transcriber", "transcribe_attachments"]
