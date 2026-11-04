"""Ingestion of unstructured email data: MIME messages, mailboxes, HTML and URLs."""

from phishguard.ingestion.html import looks_like_html, parse_html
from phishguard.ingestion.mime import iter_mbox, parse_email, parse_eml
from phishguard.ingestion.urls import extract_urls, normalize_url, url_host

__all__ = [
    "extract_urls",
    "iter_mbox",
    "looks_like_html",
    "normalize_url",
    "parse_email",
    "parse_eml",
    "parse_html",
    "url_host",
]
