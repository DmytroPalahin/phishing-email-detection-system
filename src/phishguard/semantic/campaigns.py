"""Unsupervised campaign discovery: cluster phishing emails by meaning.

Attackers reuse templates, so a "campaign" is a dense region in semantic
space. We cluster embeddings with k-means and describe each cluster with
**class-based TF-IDF** terms (as in BERTopic): the terms whose mean TF-IDF
inside the cluster most exceeds their corpus-wide mean.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from phishguard.semantic.encoders import STOP_WORDS, TextEncoder


class Campaign(BaseModel):
    """One discovered cluster of semantically similar emails."""

    cluster: int
    size: int
    share: float
    top_terms: list[str]
    example_subjects: list[str]


def discover_campaigns(
    texts: Sequence[str],
    subjects: Sequence[str],
    encoder: TextEncoder,
    *,
    n_clusters: int = 12,
    top_terms: int = 8,
    examples: int = 3,
    seed: int = 42,
) -> list[Campaign]:
    """Cluster ``texts`` and describe each cluster.

    Args:
        texts: Normalised email texts (typically the phishing class only).
        subjects: Original subjects, used for human-readable examples.
        encoder: A fitted :class:`~phishguard.semantic.encoders.TextEncoder`.
        n_clusters: Number of campaigns to extract.
        top_terms: Descriptive terms per campaign.
        examples: Example subjects per campaign (closest to the centroid).
        seed: Random seed.

    Returns:
        Campaigns sorted by size, largest first.
    """
    n = len(texts)
    if n < n_clusters:
        return []
    embeddings = encoder.encode(texts)
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init="auto", batch_size=4096)
    labels = km.fit_predict(embeddings)

    vec = TfidfVectorizer(
        sublinear_tf=True,
        min_df=5,
        max_df=0.5,
        stop_words=STOP_WORDS,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    tfidf = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()
    global_mean = np.asarray(tfidf.mean(axis=0)).ravel()

    campaigns = []
    for c in range(n_clusters):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            continue
        lift = np.asarray(tfidf[idx].mean(axis=0)).ravel() - global_mean
        terms = [str(vocab[i]) for i in np.argsort(-lift)[:top_terms]]
        dist = embeddings[idx] @ km.cluster_centers_[c]
        seen: dict[str, None] = {}
        for i in idx[np.argsort(-dist)]:
            subject = str(subjects[i]).strip()[:90]
            if subject and subject.lower() not in seen:
                seen[subject.lower()] = None
                if len(seen) == examples:
                    break
        campaigns.append(
            Campaign(
                cluster=c,
                size=int(idx.size),
                share=round(idx.size / n, 4),
                top_terms=terms,
                example_subjects=list(seen),
            )
        )
    return sorted(campaigns, key=lambda cp: -cp.size)
