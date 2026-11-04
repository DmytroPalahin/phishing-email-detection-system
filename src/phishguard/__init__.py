"""PhishGuard: phishing email detection with NLP, explainable indicators and semantic search.

The top-level package is kept import-light so that ``phishguard --help`` stays fast.
Heavy objects (scikit-learn pipelines, LightGBM) are loaded lazily on first access.

Example:
    >>> from phishguard import Email
    >>> email = Email(subject="Verify your account", body="Click http://bit.ly/x now")
    >>> email.sender_domain is None
    True
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from phishguard.domain import Email, Indicator, Prediction, Severity, Verdict

if TYPE_CHECKING:
    from phishguard.ingestion.mime import parse_email
    from phishguard.models.detector import PhishingDetector
    from phishguard.service import AnalysisService

__version__ = "1.0.0"

__all__ = [
    "AnalysisService",
    "Email",
    "Indicator",
    "PhishingDetector",
    "Prediction",
    "Severity",
    "Verdict",
    "__version__",
    "parse_email",
]

_LAZY = {
    "PhishingDetector": "phishguard.models.detector",
    "AnalysisService": "phishguard.service",
    "parse_email": "phishguard.ingestion.mime",
}


def __getattr__(name: str) -> Any:
    """Lazily import heavy public symbols (PEP 562)."""
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'phishguard' has no attribute {name!r}")
