"""Project-wide exceptions."""

from __future__ import annotations


class PhishGuardError(Exception):
    """Base class of all PhishGuard errors."""


class OptionalDependencyError(PhishGuardError, ImportError):
    """A feature needs an optional extra that is not installed."""

    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"'{package}' is required for this feature. Install it with "
            f"`uv sync --extra {extra}` "
            f"(or `pip install 'phishing-email-detection-system[{extra}]'`)."
        )
        self.package = package
        self.extra = extra
