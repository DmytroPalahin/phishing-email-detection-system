"""The stateless preprocessing step at the head of every model pipeline.

:class:`EmailPreprocessor` turns a frame of canonical emails into the following:

* ``text``: normalised subject + body, consumed by TF-IDF vectorisers;
* a fixed set of dense, interpretable numeric features (:data:`NUMERIC_FEATURES`).

It is a scikit-learn transformer, so it is serialised *inside* the model
artifact. Training and serving therefore run the exact same code, which removes
the train/serve skew of hand-written inference paths.

Leakage-aware feature selection: features that depend on headers (sender,
Reply-To, authentication results) are deliberately **excluded** from the
learned model. Two of the five public corpora have no headers at all, so such
features would mostly encode *which dataset* an email came from. Header signals
are handled by the rule engine instead (:mod:`phishguard.detection.indicators`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.base import BaseEstimator, TransformerMixin

from phishguard.domain import Email
from phishguard.features.url import URL_FEATURES, aggregate_url_features
from phishguard.ingestion.html import count_forms, looks_like_html, parse_html
from phishguard.ingestion.urls import DOMAIN_PATTERN, extract_urls, same_site, url_host
from phishguard.text.lexicons import BRANDS, CREDENTIALS, FINANCIAL, THREAT, URGENCY, VISHING
from phishguard.text.normalize import normalize_text

FRAME_COLUMNS: tuple[str, ...] = ("subject", "body", "html")

TEXT_FEATURES: tuple[str, ...] = (
    "log_chars",
    "log_words",
    "subject_chars",
    "uppercase_ratio",
    "digit_ratio",
    "exclamation_count",
    "subject_all_caps",
    "subject_is_reply",
    "obfuscated_tokens",
    "has_html",
    "html_form_count",
    "link_text_mismatch",
)
LEXICON_FEATURES: tuple[str, ...] = tuple(
    f"lex_{lex.name}" for lex in (URGENCY, CREDENTIALS, FINANCIAL, THREAT, VISHING, BRANDS)
)
NUMERIC_FEATURES: tuple[str, ...] = TEXT_FEATURES + URL_FEATURES + LEXICON_FEATURES

_OBFUSCATED = re.compile(r"\b(?=\w*[a-z])(?=\S*[@$0-9|!])[a-z@$0-9|!]{4,}\b", re.IGNORECASE)
_REPLY = re.compile(r"^\s*(re|fw|fwd|tr)\s*:", re.IGNORECASE)


def emails_to_frame(emails: Iterable[Email]) -> pd.DataFrame:
    """Convert :class:`Email` objects to the frame schema the pipelines expect."""
    rows = [
        {"subject": e.subject or "", "body": e.analysis_text(), "html": e.html or ""}
        for e in emails
    ]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def prepare_row(subject: str, body: str, html: str, *, max_chars: int) -> dict[str, Any]:
    """Compute the ``text`` column and numeric features for one email."""
    subject = subject or ""
    body = body or ""
    html = html or ""
    links = []
    if not html and looks_like_html(body):
        html = body
    if html:
        html_text, links = parse_html(html[: max_chars * 2])
        if not body.strip() or body is html:
            body = html_text
    body = body[:max_chars]
    raw = f"{subject}\n{body}"

    urls = extract_urls(raw)
    urls.extend(link.href for link in links if link.href.startswith(("http", "www")))
    letters = [c for c in raw if c.isalpha()]
    n_letters = max(len(letters), 1)

    features: dict[str, float] = {
        "log_chars": math.log1p(len(raw)),
        "log_words": math.log1p(len(raw.split())),
        "subject_chars": float(min(len(subject), 300)),
        "uppercase_ratio": sum(c.isupper() for c in letters) / n_letters,
        "digit_ratio": sum(c.isdigit() for c in raw) / max(len(raw), 1),
        "exclamation_count": math.log1p(raw.count("!")),
        "subject_all_caps": float(len(subject) >= 8 and subject.isupper()),
        "subject_is_reply": float(bool(_REPLY.match(subject))),
        "obfuscated_tokens": math.log1p(len(_OBFUSCATED.findall(raw))),
        "has_html": float(bool(html)),
        "html_form_count": float(count_forms(html)),
        "link_text_mismatch": float(count_link_mismatches(links)),
    }
    url_feats = aggregate_url_features(urls)
    url_feats["url_count"] = math.log1p(url_feats["url_count"])
    url_feats["url_max_length"] = math.log1p(url_feats["url_max_length"])
    features.update(url_feats)
    for lex in (URGENCY, CREDENTIALS, FINANCIAL, THREAT, VISHING, BRANDS):
        features[f"lex_{lex.name}"] = math.log1p(lex.count(raw))

    return {"text": normalize_text(raw, max_chars=max_chars), **features}


def count_link_mismatches(links: Sequence[Any]) -> int:
    """Count anchors whose *visible* text names a different domain than the target.

    ``<a href="http://evil.ru/login">https://www.paypal.com</a>`` is the classic
    deceptive-link pattern.
    """
    count = 0
    for link in links:
        shown = DOMAIN_PATTERN.search(link.text or "")
        if not shown:
            continue
        shown_host = url_host(shown.group(0)).removeprefix("www.")
        target_host = url_host(link.href).removeprefix("www.")
        if shown_host and target_host and not same_site(shown_host, target_host):
            count += 1
    return count


class EmailPreprocessor(TransformerMixin, BaseEstimator):
    """Stateless transformer: canonical email frame → ``text`` + numeric features.

    Args:
        max_chars: Per-email truncation limit (bounds worst-case latency).
        n_jobs: Parallelism for large batches (training). ``1`` at serving time.
    """

    def __init__(self, max_chars: int = 20_000, n_jobs: int = 1) -> None:
        self.max_chars = max_chars
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: Any = None) -> EmailPreprocessor:  # noqa: ARG002
        """No-op: this transformer has no learned state."""
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Prepare a frame with columns :data:`FRAME_COLUMNS`."""
        # Missing columns get "" directly; object dtype keeps fillna("") valid under pandas 4.
        frame = X.reindex(columns=list(FRAME_COLUMNS), fill_value="").astype(object).fillna("")
        triples = list(
            zip(
                frame["subject"].astype(str),
                frame["body"].astype(str),
                frame["html"].astype(str),
                strict=True,
            )
        )
        if self.n_jobs == 1 or len(triples) < 2_000:
            rows = [prepare_row(s, b, h, max_chars=self.max_chars) for s, b, h in triples]
        else:
            n_chunks = effective_n_jobs(self.n_jobs) * 4
            chunks = np.array_split(np.arange(len(triples)), n_chunks)
            parts: list[list[dict[str, Any]]] = Parallel(n_jobs=self.n_jobs)(  # pyright: ignore[reportAssignmentType]
                delayed(_prepare_chunk)([triples[i] for i in idx], self.max_chars) for idx in chunks
            )
            rows = [row for part in parts for row in part]
        out = pd.DataFrame(rows, columns=["text", *NUMERIC_FEATURES])
        out.index = X.index
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:  # noqa: ARG002
        """Output column names."""
        return np.asarray(["text", *NUMERIC_FEATURES], dtype=object)


def _prepare_chunk(triples: list[tuple[str, str, str]], max_chars: int) -> list[dict[str, Any]]:
    return [prepare_row(s, b, h, max_chars=max_chars) for s, b, h in triples]
