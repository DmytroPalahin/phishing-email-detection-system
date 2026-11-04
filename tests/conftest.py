"""Shared fixtures. Everything runs on synthetic data, so CI needs no downloads."""

from __future__ import annotations

import pandas as pd
import pytest

from phishguard.datasets import generate_synthetic_corpus
from phishguard.models import PhishingDetector
from phishguard.semantic import SemanticIndex
from phishguard.service import AnalysisService
from phishguard.training import TrainConfig, TrainingResult, train
from tests.helpers import FakeTranscriber, small_config


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    df = generate_synthetic_corpus(400, seed=1)
    # Give cross-corpus evaluation a mixed-label corpus to hold out.
    df.loc[df.index % 3 == 0, "source"] = "synthetic_mixed"
    return df


@pytest.fixture(scope="session")
def training_run(
    tmp_path_factory: pytest.TempPathFactory, synthetic_df: pd.DataFrame
) -> tuple[TrainingResult, TrainConfig]:
    tmp = tmp_path_factory.mktemp("run")
    config = small_config(tmp)
    return train(config, synthetic_df), config


@pytest.fixture(scope="session")
def detector(training_run: tuple[TrainingResult, TrainConfig]) -> PhishingDetector:
    result, _ = training_run
    return PhishingDetector.load(result.artifact_dir)


@pytest.fixture(scope="session")
def index(training_run: tuple[TrainingResult, TrainConfig]) -> SemanticIndex:
    result, _ = training_run
    assert result.index_dir is not None
    return SemanticIndex.load(result.index_dir)


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def service(detector: PhishingDetector, index: SemanticIndex) -> AnalysisService:
    return AnalysisService(detector, index, similar_k=3)
