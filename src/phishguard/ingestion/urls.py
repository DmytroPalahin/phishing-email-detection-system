"""URL extraction from free text, including defanged URLs (``hxxp://evil[.]com``)."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

# Scheme-qualified URLs, bare ``www.`` hosts, and the common defanged spellings
# that threat-intel reports and forwarded abuse reports use.
URL_PATTERN = re.compile(
    r"""(?ix)
    \b(?:
        (?:h[tx]{2}ps?|ftp)(?::|\[:\])//   # http://, hxxps://, http[:]//
      | www\.
    )
    [^\s<>"'`{}|\\^]+
    """
)
# Something that *looks like* a domain, used to read link text and display names.
DOMAIN_PATTERN = re.compile(r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}", re.IGNORECASE)
_TRAILING = ".,;:!?)]}'\""
_DEFANG = (("hxxp", "http"), ("[.]", "."), ("(.)", "."), ("[:]", ":"))


def refang(url: str) -> str:
    """Undo common URL defanging so the URL can be parsed."""
    out = url
    for old, new in _DEFANG:
        out = re.sub(re.escape(old), new, out, flags=re.IGNORECASE)
    return out


def normalize_url(url: str) -> str:
    """Refang, strip trailing punctuation and add a scheme to bare ``www.`` URLs."""
    url = refang(url.strip()).rstrip(_TRAILING)
    if url.lower().startswith("www."):
        url = "http://" + url
    return url


def extract_urls(text: str, *, limit: int = 200) -> list[str]:
    """Return de-duplicated URLs in order of first appearance.

    Args:
        text: Arbitrary text (plain-text body, subject, transcript).
        limit: Hard cap protecting against pathological inputs.

    Returns:
        Normalised URLs.
    """
    seen: dict[str, None] = {}
    for match in URL_PATTERN.finditer(text or ""):
        url = normalize_url(match.group(0))
        if len(url) > 10 and url not in seen:
            seen[url] = None
            if len(seen) >= limit:
                break
    return list(seen)


def url_host(url: str) -> str:
    """Lower-cased host of a URL without credentials or port; empty if unparsable."""
    try:
        parts = urlsplit(url if "//" in url else "http://" + url)
        host = (parts.hostname or "").lower().strip(".")
    except ValueError:
        return ""
    return "" if any(c.isspace() for c in host) else host


def same_site(a: str, b: str) -> bool:
    """Whether two hosts belong to the same site (equal, or one is a subdomain)."""
    a, b = a.removeprefix("www."), b.removeprefix("www.")
    return a == b or a.endswith("." + b) or b.endswith("." + a)
