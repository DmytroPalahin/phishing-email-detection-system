"""HTML-to-text conversion and link extraction.

Phishing relies heavily on HTML: hidden text, forms and links whose visible
text differs from their real target. We keep both the readable text (for NLP)
and the ``(href, text)`` pairs (for the link-mismatch indicator).
"""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

from phishguard.domain import Link

_HTML_HINT = re.compile(r"<\s*(?:html|body|div|table|a\s|p\b|br\b|span|font|img)", re.IGNORECASE)
_WS = re.compile(r"[ \t\r\f\v]+")
_INVISIBLE = ("script", "style", "head", "noscript", "template")
_BLOCKS = (
    "p",
    "div",
    "li",
    "tr",
    "td",
    "th",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "section",
)


def looks_like_html(text: str) -> bool:
    """Cheap heuristic: does this body contain HTML markup?"""
    return bool(text) and _HTML_HINT.search(text[:20_000]) is not None


def parse_html(html: str) -> tuple[str, list[Link]]:
    """Convert HTML to readable text and collect its hyperlinks.

    Args:
        html: Raw HTML.

    Returns:
        ``(text, links)``: whitespace-normalised visible text and anchors.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_INVISIBLE):
        tag.decompose()

    links: list[Link] = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if href and not href.startswith(("#", "mailto:")):
            links.append(Link(href=href, text=anchor.get_text(" ", strip=True)[:300]))

    # Inline tags are joined *without* a separator, which also undoes the
    # "<b>P</b>ayPal" obfuscation trick. Block tags end a line.
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(_BLOCKS):
        block.append("\n")
    lines = (_WS.sub(" ", line).strip() for line in soup.get_text("").splitlines())
    text = "\n".join(line for line in lines if line)
    return text, links


def count_forms(html: str | None) -> int:
    """Number of ``<form>`` elements: credential-harvesting forms embedded in mail."""
    return len(re.findall(r"<\s*form\b", html or "", flags=re.IGNORECASE))
