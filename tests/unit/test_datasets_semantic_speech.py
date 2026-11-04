from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phishguard.datasets import (
    CORPORA,
    build_dataset,
    content_key,
    generate_synthetic_corpus,
    load_dataset,
)
from phishguard.datasets.corpora import CorpusSpec
from phishguard.domain import Attachment, Email, SimilarEmail
from phishguard.errors import OptionalDependencyError
from phishguard.models.detector import ArtifactIntegrityError
from phishguard.semantic import LsaEncoder, SemanticIndex, TextEncoder, discover_campaigns
from phishguard.speech import transcribe_attachments
from phishguard.text.normalize import normalize_text
from tests.helpers import FakeTranscriber, wav_bytes


# ── Datasets ───────────────────────────────────────────────────────────────────
def _write(path: Path, header: str, rows: list[str]) -> None:
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(
        raw / "a.csv",
        "subject,body,label",
        ['"Hello","Meeting at 10",0', '"WIN","Free money!",1', '"hello","meeting at 10!",0'],
    )
    _write(
        raw / "b.csv",
        "sender,receiver,date,subject,body,urls,label",
        [
            'x@y.com,,,"Conflict","same text",0,1',
            'x@y.com,,,"conflict","Same text.",0,0',
            'z@y.com,,,"Lotto","you won",1,1',
        ],
    )
    return raw


SPECS = (
    CorpusSpec("a", "a.csv", "A", "spam", False, ""),
    CorpusSpec("b", "b.csv", "B", "phishing", True, ""),
)


def test_content_key_is_case_and_punctuation_insensitive() -> None:
    assert content_key("Hello", "World!") == content_key("hello", "world")
    assert content_key("a", "b") != content_key("a", "c")


def test_build_dataset_dedupes_and_drops_conflicts(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "emails.parquet"
    report = build_dataset(raw_dir, out, SPECS)
    df = load_dataset(out)
    assert report.rows_raw == 6
    assert report.duplicates_removed == 1
    assert report.label_conflicts_removed == 2
    assert report.rows_final == df.height == 3
    assert report.sources["b"].malicious == 1
    assert json.loads(out.with_suffix(".report.json").read_text())["rows_final"] == 3
    assert set(df.columns) >= {"id", "source", "label", "subject", "body", "sender"}


def test_build_dataset_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        build_dataset(tmp_path, tmp_path / "x.parquet", CORPORA)


def test_synthetic_corpus_is_deterministic_and_balanced() -> None:
    a, b = generate_synthetic_corpus(50, seed=3), generate_synthetic_corpus(50, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert a["label"].sum() == 25


# ── Semantic ───────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def corpus() -> pd.DataFrame:
    df = generate_synthetic_corpus(200, seed=5)
    df["text"] = [
        normalize_text(f"{s}\n{b}") for s, b in zip(df["subject"], df["body"], strict=True)
    ]
    return df


def test_lsa_encoder_shapes_and_norms(corpus: pd.DataFrame) -> None:
    enc = LsaEncoder(n_components=8).fit(corpus["text"].tolist())
    assert isinstance(enc, TextEncoder)
    Z = enc.encode(corpus["text"].head(5).tolist())
    assert Z.shape == (5, 8) and Z.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(Z, axis=1), 1.0, rtol=1e-5)


def test_lsa_requires_fit() -> None:
    with pytest.raises(RuntimeError):
        LsaEncoder().encode(["x"])


def test_index_search_save_load(corpus: pd.DataFrame, tmp_path: Path) -> None:
    index = SemanticIndex.build(LsaEncoder(n_components=8), corpus["text"].tolist(), corpus)
    query = normalize_text("Your package could not be delivered, delivery fee card number")
    hits = index.search(query, k=3)
    assert len(hits) == 3 and hits[0].score >= hits[-1].score
    assert all(h.label == 1 for h in hits)
    assert SemanticIndex.knn_score(hits) == pytest.approx(1.0)

    index.save(tmp_path / "idx")
    loaded = SemanticIndex.load(tmp_path / "idx")
    assert len(loaded) == len(index)
    assert loaded.search(query, k=1)[0].id == hits[0].id

    (tmp_path / "idx" / "encoder.joblib").write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError):
        SemanticIndex.load(tmp_path / "idx")


def test_index_edge_cases(corpus: pd.DataFrame) -> None:
    enc = LsaEncoder(n_components=4).fit(corpus["text"].tolist())
    empty = SemanticIndex(
        enc,
        np.zeros((0, 4), np.float32),
        pd.DataFrame(columns=["id", "label", "source", "subject"]),
    )
    assert empty.search("anything") == []
    assert SemanticIndex.knn_score([]) is None
    assert (
        SemanticIndex.knn_score([SimilarEmail(id="a", score=-0.2, label=1, source="s", subject="")])
        is None
    )
    with pytest.raises(ValueError, match="same length"):
        SemanticIndex(enc, np.zeros((2, 4), np.float32), corpus.head(3))


def test_discover_campaigns(corpus: pd.DataFrame) -> None:
    phish = corpus[corpus["label"] == 1]
    enc = LsaEncoder(n_components=8).fit(phish["text"].tolist())
    campaigns = discover_campaigns(
        phish["text"].tolist(), phish["subject"].tolist(), enc, n_clusters=3
    )
    assert len(campaigns) == 3
    assert sum(c.size for c in campaigns) == len(phish)
    assert campaigns[0].size >= campaigns[-1].size
    assert all(c.top_terms and c.example_subjects for c in campaigns)
    assert discover_campaigns(["a"], ["s"], enc, n_clusters=3) == []


# ── Speech ─────────────────────────────────────────────────────────────────────
def test_transcribe_attachments_only_audio() -> None:
    fake = FakeTranscriber("call back now")
    email = Email(
        attachments=[
            Attachment(filename="vm.wav", content_type="audio/wav", payload=wav_bytes()),
            Attachment(filename="doc.pdf", content_type="application/pdf", payload=b"%PDF"),
        ]
    )
    out = transcribe_attachments(email, fake)
    assert out.transcripts == ["call back now"] and fake.calls == 1
    assert transcribe_attachments(Email(), fake).transcripts == []


def test_faster_whisper_adapter_with_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    seg = types.SimpleNamespace(start=0.0, end=1.234, text=" Hello, this is your bank. ")
    info = types.SimpleNamespace(language="en", language_probability=0.98765, duration=1.5)

    class FakeModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.kwargs = kwargs

        def transcribe(self, source: object, **kwargs: object) -> tuple[list[object], object]:
            assert kwargs["vad_filter"] is True
            return [seg], info

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel)
    )
    from phishguard.speech import load_transcriber

    transcript = load_transcriber("tiny").transcribe(np.zeros(16_000, dtype=np.float32))
    assert transcript.text == "Hello, this is your bank."
    assert transcript.language == "en" and transcript.language_probability == 0.988
    assert transcript.segments[0].end == 1.23


def test_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    from phishguard.speech.whisper import FasterWhisperTranscriber

    with pytest.raises(OptionalDependencyError, match="uv sync --extra stt"):
        FasterWhisperTranscriber()


def test_sbert_encoder_with_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeST:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_sentence_embedding_dimension(self) -> int:
            return 3

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            assert kwargs["normalize_embeddings"] is True
            return np.ones((len(texts), 3)) / np.sqrt(3)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST)
    )
    from phishguard.semantic.sbert import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder("fake")
    assert enc.fit(["x"]) is enc and enc.dim == 3
    assert enc.encode(["a", "b"]).shape == (2, 3)
    assert enc.__getstate__()["_model"] is None


def test_decode_audio_resamples_to_16k_mono() -> None:
    pytest.importorskip("av")
    from phishguard.speech.whisper import SAMPLE_RATE, decode_audio

    waveform = decode_audio(wav_bytes(seconds=0.5, rate=8_000))
    assert waveform.dtype == np.float32 and waveform.ndim == 1
    assert abs(len(waveform) - 0.5 * SAMPLE_RATE) < 0.05 * SAMPLE_RATE
    assert 0 < np.abs(waveform).max() <= 1.0
