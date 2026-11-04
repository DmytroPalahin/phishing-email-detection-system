"""Lexical URL analysis. It needs no network access: no DNS, no WHOIS, no fetching.

Offline features keep inference deterministic, fast and safe, because we never
contact attacker infrastructure. Reputation lookups (domain age, threat-intel
feeds) belong to a separate enrichment service. See ``docs/architecture.md``.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

from phishguard.ingestion.urls import url_host

URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co", "is.gd", "buff.ly", "rebrand.ly",
    "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "s.id", "short.io", "bl.ink", "t.ly", "lnkd.in",
})  # fmt: skip

# Low-cost TLDs that are heavily over-represented in phishing feeds. This is
# an illustrative list. Production systems should curate it from threat intel.
SUSPICIOUS_TLDS = frozenset({
    "zip", "mov", "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "work",
    "country", "kim", "loan", "men", "review", "support", "rest", "fit", "icu", "cam",
})  # fmt: skip

URL_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "account", "update", "secure", "security",
    "bank", "confirm", "password", "webscr", "wallet", "billing", "unlock", "auth",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class UrlAnalysis:
    """Lexical properties of a single URL."""

    url: str
    host: str
    is_ip: bool
    is_shortened: bool
    is_punycode: bool
    has_at_symbol: bool
    subdomain_depth: int
    suspicious_tld: bool
    nonstandard_port: bool
    uses_https: bool
    keyword_hits: int
    length: int

    @property
    def tld(self) -> str:
        """Last host label."""
        return self.host.rsplit(".", 1)[-1] if "." in self.host else ""


def analyze_url(url: str) -> UrlAnalysis:
    """Compute lexical risk properties of a URL.

    Args:
        url: A URL, ideally normalised with :func:`~phishguard.ingestion.urls.normalize_url`.

    Returns:
        A frozen :class:`UrlAnalysis`.
    """
    host = url_host(url)
    try:
        parts = urlsplit(url if "//" in url else "http://" + url)
        port = parts.port
        netloc = parts.netloc
        scheme = parts.scheme.lower()
    except ValueError:
        port, netloc, scheme = None, "", ""
    labels = [label for label in host.split(".") if label]
    lowered = url.lower()
    return UrlAnalysis(
        url=url,
        host=host,
        is_ip=_is_ip(host),
        is_shortened=host.removeprefix("www.") in URL_SHORTENERS,
        is_punycode=any(label.startswith("xn--") for label in labels) or not host.isascii(),
        has_at_symbol="@" in netloc,
        subdomain_depth=max(len(labels) - 2, 0),
        suspicious_tld=bool(labels) and labels[-1] in SUSPICIOUS_TLDS,
        nonstandard_port=port not in (None, 80, 443),
        uses_https=scheme == "https",
        keyword_hits=sum(kw in lowered for kw in URL_KEYWORDS),
        length=len(url),
    )


URL_FEATURES: tuple[str, ...] = (
    "url_count",
    "url_unique_domains",
    "url_max_length",
    "url_https_ratio",
    "url_ip_count",
    "url_shortened_count",
    "url_punycode_count",
    "url_at_symbol_count",
    "url_max_subdomain_depth",
    "url_suspicious_tld_count",
    "url_nonstandard_port_count",
    "url_keyword_hits",
)


def aggregate_url_features(urls: Iterable[str]) -> dict[str, float]:
    """Aggregate per-URL analyses into fixed-size email-level features."""
    analyses = [analyze_url(u) for u in urls]
    if not analyses:
        return dict.fromkeys(URL_FEATURES, 0.0)
    n = len(analyses)
    return {
        "url_count": float(n),
        "url_unique_domains": float(len({a.host for a in analyses if a.host})),
        "url_max_length": float(max(a.length for a in analyses)),
        "url_https_ratio": sum(a.uses_https for a in analyses) / n,
        "url_ip_count": float(sum(a.is_ip for a in analyses)),
        "url_shortened_count": float(sum(a.is_shortened for a in analyses)),
        "url_punycode_count": float(sum(a.is_punycode for a in analyses)),
        "url_at_symbol_count": float(sum(a.has_at_symbol for a in analyses)),
        "url_max_subdomain_depth": float(max(a.subdomain_depth for a in analyses)),
        "url_suspicious_tld_count": float(sum(a.suspicious_tld for a in analyses)),
        "url_nonstandard_port_count": float(sum(a.nonstandard_port for a in analyses)),
        "url_keyword_hits": float(sum(a.keyword_hits for a in analyses)),
    }


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True
