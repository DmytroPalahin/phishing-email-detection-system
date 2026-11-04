"""Public email corpora: loading, schema harmonisation, de-duplication.

The five raw CSVs come from different decades, collection methods and label
definitions. :func:`build_dataset` turns them into one canonical, de-duplicated
Parquet table, the single source of truth for training and evaluation.

Polars is used here because it is the fastest path through ~140 MB of
multi-line quoted CSV, and its lazy expressions keep the cleaning steps declarative.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic import BaseModel

CANONICAL_COLUMNS = ("id", "source", "label", "subject", "body", "sender", "receiver", "date")


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    """Metadata of one raw corpus."""

    name: str
    filename: str
    title: str
    positive_class: str
    has_headers: bool
    reference: str


CORPORA: tuple[CorpusSpec, ...] = (
    CorpusSpec(
        "ceas_08", "ceas_08.csv", "CEAS 2008 Live Spam Challenge", "spam / phishing", True,
        "Conference on Email and Anti-Spam (CEAS), 2008 challenge corpus.",
    ),
    CorpusSpec(
        "enron", "enron.csv", "Enron-Spam", "spam", False,
        "Metsis, Androutsopoulos & Paliouras, 'Spam Filtering with Naive Bayes - Which Naive "
        "Bayes?', CEAS 2006.",
    ),
    CorpusSpec(
        "ling", "ling.csv", "Ling-Spam", "spam", False,
        "Androutsopoulos et al., 'An Evaluation of Naive Bayesian Anti-Spam Filtering', 2000.",
    ),
    CorpusSpec(
        "nazario", "nazario.csv", "Nazario phishing corpus", "phishing", True,
        "J. Nazario, phishing email corpus (monkey.org).",
    ),
    CorpusSpec(
        "nigerian_fraud", "nigerian_fraud.csv", "Nigerian / 419 fraud", "advance-fee fraud", True,
        "Radev, CLAIR collection of fraud email, ACL Data and Code Repository, 2008.",
    ),
)  # fmt: skip


class SourceStats(BaseModel):
    """Per-corpus counts after cleaning."""

    rows_raw: int
    rows_clean: int
    legitimate: int
    malicious: int


class DatasetReport(BaseModel):
    """What :func:`build_dataset` did, persisted next to the Parquet file."""

    output: str
    rows_raw: int
    rows_final: int
    empty_removed: int
    duplicates_removed: int
    label_conflicts_removed: int
    legitimate: int
    malicious: int
    sources: dict[str, SourceStats]


_KEY_STRIP = re.compile(r"[^0-9a-z]+")


def content_key(subject: str, body: str) -> str:
    """Stable fingerprint of an email's content, robust to case and punctuation.

    Python's ``hashlib`` is used instead of ``pl.Expr.hash``, because Polars
    hashes are not stable across versions and these keys are persisted.
    """
    norm = _KEY_STRIP.sub(" ", f"{subject} {body}".lower()).split()
    return hashlib.sha1(" ".join(norm).encode(), usedforsecurity=False).hexdigest()[:16]


def load_corpus(raw_dir: Path, spec: CorpusSpec) -> pl.DataFrame:
    """Read one raw CSV into the canonical column set (all strings + int label)."""
    df = pl.read_csv(raw_dir / spec.filename, infer_schema_length=0, truncate_ragged_lines=True)
    exprs = [
        pl.col(c).fill_null("").str.strip_chars().alias(c)
        if c in df.columns
        else pl.lit("").alias(c)
        for c in ("subject", "body", "sender", "receiver", "date")
    ]
    return df.select(
        pl.lit(spec.name).alias("source"),
        pl.col("label").cast(pl.Int8, strict=False).alias("label"),
        *exprs,
    ).filter(pl.col("label").is_in([0, 1]))


def build_dataset(
    raw_dir: str | Path,
    output: str | Path,
    corpora: tuple[CorpusSpec, ...] = CORPORA,
) -> DatasetReport:
    """Build the canonical dataset.

    Steps:
        1. Load and harmonise every corpus.
        2. Drop rows with neither subject nor body.
        3. Fingerprint content (:func:`content_key`).
        4. Drop fingerprints with *conflicting* labels. Both copies go, because
           neither label can be trusted.
        5. Drop the remaining exact duplicates (keep first), which prevents
           train/test leakage through copies.

    Args:
        raw_dir: Directory with the raw CSV files.
        output: Destination ``.parquet`` path; a ``.report.json`` is written next to it.
        corpora: Which corpora to include.

    Returns:
        A :class:`DatasetReport`.
    """
    raw_dir, output = Path(raw_dir), Path(output)
    missing = [c.filename for c in corpora if not (raw_dir / c.filename).exists()]
    if missing:
        msg = f"Missing raw files in {raw_dir}: {missing}. See data/README.md to download them."
        raise FileNotFoundError(msg)

    raw = pl.concat([load_corpus(raw_dir, c) for c in corpora], how="vertical")
    rows_raw = raw.height
    raw_counts = raw.group_by("source").len()

    df = raw.filter((pl.col("subject").str.len_chars() + pl.col("body").str.len_chars()) > 0)
    empty_removed = rows_raw - df.height

    df = df.with_columns(
        pl.struct("subject", "body")
        .map_elements(lambda r: content_key(r["subject"], r["body"]), return_dtype=pl.String)
        .alias("id")
    )
    conflicts = df.group_by("id").agg(pl.col("label").n_unique().alias("n")).filter(pl.col("n") > 1)
    n_conflict_rows = df.join(conflicts, on="id", how="semi").height
    df = df.join(conflicts, on="id", how="anti")
    before = df.height
    df = df.unique(subset="id", keep="first", maintain_order=True)
    duplicates_removed = before - df.height

    df = df.select(CANONICAL_COLUMNS)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output, compression="zstd")

    clean_counts = df.group_by("source", "label").len()
    sources = {}
    for spec in corpora:
        sub = clean_counts.filter(pl.col("source") == spec.name)
        legit = int(sub.filter(pl.col("label") == 0)["len"].sum())
        mal = int(sub.filter(pl.col("label") == 1)["len"].sum())
        sources[spec.name] = SourceStats(
            rows_raw=int(raw_counts.filter(pl.col("source") == spec.name)["len"].sum()),
            rows_clean=legit + mal,
            legitimate=legit,
            malicious=mal,
        )
    report = DatasetReport(
        output=str(output),
        rows_raw=rows_raw,
        rows_final=df.height,
        empty_removed=empty_removed,
        duplicates_removed=duplicates_removed,
        label_conflicts_removed=n_conflict_rows,
        legitimate=int((df["label"] == 0).sum()),
        malicious=int((df["label"] == 1).sum()),
        sources=sources,
    )
    output.with_suffix(".report.json").write_text(report.model_dump_json(indent=2))
    return report


def load_dataset(path: str | Path) -> pl.DataFrame:
    """Load the canonical Parquet dataset."""
    return pl.read_parquet(path)
