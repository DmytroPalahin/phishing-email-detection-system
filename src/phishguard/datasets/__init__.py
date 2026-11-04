"""Datasets: public corpora harmonisation and a synthetic generator."""

from phishguard.datasets.corpora import (
    CORPORA,
    CorpusSpec,
    DatasetReport,
    build_dataset,
    content_key,
    load_dataset,
)
from phishguard.datasets.synthetic import generate_synthetic_corpus

__all__ = [
    "CORPORA",
    "CorpusSpec",
    "DatasetReport",
    "build_dataset",
    "content_key",
    "generate_synthetic_corpus",
    "load_dataset",
]
