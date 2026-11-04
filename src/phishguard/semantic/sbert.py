"""Multilingual sentence-transformer encoder (optional ``embeddings`` extra).

``paraphrase-multilingual-MiniLM-L12-v2`` maps 50+ languages into one shared
space, so a French email and its English template are near neighbours.
Install with ``uv sync --extra embeddings``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from phishguard.errors import OptionalDependencyError

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SentenceTransformerEncoder:
    """Pre-trained transformer encoder; ``fit`` is a no-op."""

    name = "sbert"

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
                    SentenceTransformer,
                )
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise OptionalDependencyError("sentence-transformers", "embeddings") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        """Embedding dimension reported by the model."""
        return int(self._load().get_sentence_embedding_dimension())

    def fit(self, texts: Sequence[str]) -> SentenceTransformerEncoder:  # noqa: ARG002
        """No-op: the encoder is pre-trained."""
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-norm float32 embeddings."""
        vectors = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def __getstate__(self) -> dict[str, Any]:
        """Persist the configuration only, never the network weights."""
        return {"model_name": self.model_name, "batch_size": self.batch_size, "_model": None}
