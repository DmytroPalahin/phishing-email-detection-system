"""Text encoders that map emails into a dense semantic vector space.

The default :class:`LsaEncoder` is **Latent Semantic Analysis** (Deerwester et
al., 1990): a truncated SVD of the TF-IDF matrix. It projects documents onto
latent "topics", so emails that share meaning but not exact words end up close
together. It is small, fast, fully offline and needs no GPU.

For cross-lingual semantics (e.g. matching a French phishing email to its
English template), :mod:`phishguard.semantic.sbert` offers multilingual
sentence-transformer embeddings as a drop-in replacement.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

# fmt: off
FRENCH_STOP_WORDS = frozenset({
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "et", "eux",
    "il", "je", "la", "le", "les", "leur", "lui", "ma", "mais", "me", "meme", "mes", "moi",
    "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "qui",
    "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi", "ton", "tu", "un", "une", "vos",
    "votre", "vous", "est", "sont", "ete", "etre", "avoir",
})
# fmt: on
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | FRENCH_STOP_WORDS)


@runtime_checkable
class TextEncoder(Protocol):
    """Anything that turns texts into L2-normalised float32 vectors."""

    name: str

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        ...

    def fit(self, texts: Sequence[str]) -> TextEncoder:
        """Learn the embedding space (no-op for pre-trained encoders)."""
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array with unit-norm rows."""
        ...


class LsaEncoder:
    """TF-IDF → truncated SVD → L2 normalisation.

    Args:
        n_components: Number of latent dimensions.
        max_features: Vocabulary size of the TF-IDF step.
        min_df: Minimum document frequency of a term.
        seed: Random seed of the randomized SVD.
    """

    name = "lsa"

    def __init__(
        self, n_components: int = 256, max_features: int = 50_000, min_df: int = 2, seed: int = 42
    ) -> None:
        self.n_components = n_components
        self.max_features = max_features
        self.min_df = min_df
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None

    @property
    def dim(self) -> int:
        """Embedding dimension (may be capped by the vocabulary size)."""
        return int(self.svd.n_components) if self.svd is not None else self.n_components

    def fit(self, texts: Sequence[str]) -> LsaEncoder:
        """Fit TF-IDF and SVD on a corpus."""
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            min_df=self.min_df,
            max_df=0.5,
            max_features=self.max_features,
            stop_words=STOP_WORDS,
            dtype=cast(Any, np.float32),
        )
        X = self.vectorizer.fit_transform(texts)
        n_components = max(1, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=self.seed, n_iter=7)
        self.svd.fit(X)
        return self

    def tfidf(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """TF-IDF matrix in the fitted vocabulary."""
        if self.vectorizer is None:
            msg = "LsaEncoder is not fitted"
            raise RuntimeError(msg)
        return sparse.csr_matrix(self.vectorizer.transform(texts))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Project texts into the latent semantic space."""
        if self.svd is None:
            msg = "LsaEncoder is not fitted"
            raise RuntimeError(msg)
        latent = self.svd.transform(self.tfidf(texts))
        return np.asarray(normalize(latent), dtype=np.float32)
