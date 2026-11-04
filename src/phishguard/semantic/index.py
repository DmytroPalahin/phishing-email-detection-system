"""Semantic search over a labelled email corpus.

Two uses in the system:

1. **Analyst evidence**: "this email is 0.93 similar to 14 known phishing
   emails from the Nazario corpus". A nearest-neighbour explanation is easy to
   understand and verify.
2. **Second opinion**: a similarity-weighted kNN vote (:meth:`knn_score`).
   It is independent of the classifier, so disagreement flags drift or novel campaigns.

Exact cosine search with NumPy (a single matrix-vector product) handles
~10^5 vectors in a few milliseconds. Beyond ~10^6 vectors, swap in an ANN
index (FAISS / HNSW). The :class:`SemanticIndex` interface stays the same.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from phishguard.domain import SimilarEmail
from phishguard.models.detector import ArtifactIntegrityError, sha256_file
from phishguard.semantic.encoders import TextEncoder

META_COLUMNS = ("id", "label", "source", "subject")


class SemanticIndex:
    """Exact cosine-similarity index with labelled metadata."""

    def __init__(
        self, encoder: TextEncoder, embeddings: np.ndarray, metadata: pd.DataFrame
    ) -> None:
        if len(embeddings) != len(metadata):
            msg = "embeddings and metadata must have the same length"
            raise ValueError(msg)
        self.encoder = encoder
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.metadata = metadata.reset_index(drop=True)
        self._labels = self.metadata["label"].to_numpy(dtype=np.int8)

    def __len__(self) -> int:
        return len(self.metadata)

    @classmethod
    def build(
        cls,
        encoder: TextEncoder,
        texts: Sequence[str],
        metadata: pd.DataFrame,
        *,
        fit: bool = True,
    ) -> SemanticIndex:
        """Fit the encoder (optionally) and embed the corpus."""
        if fit:
            encoder.fit(texts)
        meta = metadata.reindex(columns=list(META_COLUMNS)).copy()
        meta["subject"] = meta["subject"].fillna("").astype(str).str.slice(0, 160)
        meta["id"] = meta["id"].astype(str)
        meta["source"] = meta["source"].astype(str)
        return cls(encoder, encoder.encode(texts), meta)

    def search(self, text: str, k: int = 5) -> list[SimilarEmail]:
        """Top-``k`` most similar indexed emails (``text`` must be normalised)."""
        return self.search_many([text], k)[0]

    def search_many(self, texts: Sequence[str], k: int = 5) -> list[list[SimilarEmail]]:
        """Batched :meth:`search`."""
        if not len(self) or not texts:
            return [[] for _ in texts]
        queries = self.encoder.encode(texts)
        sims = queries @ self.embeddings.T
        k = min(k, len(self))
        top = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        results = []
        for row, candidates in enumerate(top):
            ordered = candidates[np.argsort(-sims[row, candidates])]
            results.append([self._hit(int(i), float(sims[row, i])) for i in ordered])
        return results

    def _hit(self, i: int, score: float) -> SimilarEmail:
        m = self.metadata.iloc[i]
        return SimilarEmail(
            id=str(m["id"]),
            score=round(score, 4),
            label=int(m["label"]),
            source=str(m["source"]),
            subject=str(m["subject"]),
        )

    @staticmethod
    def knn_score(neighbours: Sequence[SimilarEmail]) -> float | None:
        """Similarity-weighted share of phishing neighbours, in ``[0, 1]``."""
        weights = np.array([max(n.score, 0.0) for n in neighbours])
        if not len(neighbours) or weights.sum() == 0:
            return None
        labels = np.array([n.label for n in neighbours])
        return float((weights * labels).sum() / weights.sum())

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, directory: str | Path) -> Path:
        """Write ``encoder.joblib``, ``embeddings.npy``, ``metadata.parquet``, ``index.json``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.encoder, directory / "encoder.joblib", compress=3)
        np.save(directory / "embeddings.npy", self.embeddings.astype(np.float16))
        self.metadata.to_parquet(directory / "metadata.parquet", index=False)
        manifest = {
            "encoder": self.encoder.name,
            "dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0,
            "size": len(self),
            "encoder_sha256": sha256_file(directory / "encoder.joblib"),
        }
        (directory / "index.json").write_text(json.dumps(manifest, indent=2))
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> SemanticIndex:
        """Load an index, verifying the encoder checksum before unpickling it."""
        directory = Path(directory)
        manifest = json.loads((directory / "index.json").read_text())
        encoder_path = directory / "encoder.joblib"
        if sha256_file(encoder_path) != manifest["encoder_sha256"]:
            msg = f"SHA-256 mismatch for {encoder_path}"
            raise ArtifactIntegrityError(msg)
        encoder = joblib.load(encoder_path)
        embeddings = np.load(directory / "embeddings.npy").astype(np.float32)
        metadata = pd.read_parquet(directory / "metadata.parquet")
        return cls(encoder, embeddings, metadata)
