"""faster-whisper backend (CTranslate2 Whisper, CPU-friendly int8 inference).

Install with ``uv sync --extra stt``. Model weights are downloaded from the
Hugging Face Hub on first use and cached. To pin a local copy (air-gapped
deployments), pass a directory as ``model_size``.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from phishguard.errors import OptionalDependencyError
from phishguard.speech.transcriber import Segment, Transcript

SAMPLE_RATE = 16_000


def decode_audio(audio: str | Path | bytes, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any FFmpeg-readable audio (wav, aiff, mp3, m4a, ogg...) to mono float32.

    We decode ourselves with the current PyAV API instead of relying on
    faster-whisper's internal decoder, which passes an argument that PyAV >= 15 no
    longer accepts. Whisper expects 16 kHz mono input.
    """
    try:
        import av  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise OptionalDependencyError("av", "stt") from exc
    source: Any = io.BytesIO(audio) if isinstance(audio, bytes) else str(audio)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sampling_rate)
    chunks: list[np.ndarray] = []
    container: Any
    with av.open(source, mode="r") as container:
        for frame in container.decode(audio=0):
            chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
        chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


class FasterWhisperTranscriber:
    """Whisper speech recognition with voice-activity detection.

    Args:
        model_size: ``tiny``, ``base``, ``small``, ``medium``, ``large-v3`` or a local path.
        device: ``auto``, ``cpu`` or ``cuda``.
        compute_type: ``int8`` (CPU), ``float16`` (GPU), ...
        beam_size: Beam width of the decoder.
    """

    def __init__(
        self,
        model_size: str = "base",
        *,
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 5,
    ) -> None:
        try:
            from faster_whisper import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
                WhisperModel,
            )
        except ImportError as exc:
            raise OptionalDependencyError("faster-whisper", "stt") from exc
        self.model_size = model_size
        self.beam_size = beam_size
        self._model: Any = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio: str | Path | bytes | np.ndarray) -> Transcript:
        """Transcribe a file path, in-memory audio bytes or a 16 kHz float32 waveform."""
        waveform = audio if isinstance(audio, np.ndarray) else decode_audio(audio)
        segments, info = self._model.transcribe(waveform, beam_size=self.beam_size, vad_filter=True)
        parts = [
            Segment(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip())
            for s in segments
        ]
        return Transcript(
            text=" ".join(p.text for p in parts).strip(),
            language=getattr(info, "language", None),
            language_probability=_round(getattr(info, "language_probability", None)),
            duration_s=_round(getattr(info, "duration", None)),
            segments=parts,
        )


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 3)
