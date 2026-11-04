"""Text normalisation for the NLP models.

Design goals:

* **Same function at training and serving time**, so there is no train/serve skew.
* **Mask high-cardinality entities** (URLs, addresses, numbers, amounts) with
  placeholder tokens. The model learns "this email contains a URL", not
  "this email contains http://x7f3.example/abc", which never repeats.
* **Remove corpus artefacts.** Enron and Ling-Spam were tokenised by their
  authors (``"hello , world ."``). Stripping punctuation and collapsing
  whitespace keeps the model from learning which dataset an email came from
  instead of whether it is malicious.
"""

from __future__ import annotations

import re
import unicodedata

from phishguard.ingestion.urls import URL_PATTERN

URL_TOKEN = " __url__ "
EMAIL_TOKEN = " __email__ "
MONEY_TOKEN = " __money__ "
NUMBER_TOKEN = " __num__ "
PHONE_TOKEN = " __phone__ "

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_MONEY = re.compile(
    r"(?:[$€£¥]\s?\d[\d,.\s]*\d?(?:\s?(?:k|m|million|billion))?)"
    r"|(?:\b\d[\d,.]*\s?(?:usd|eur|gbp|dollars?|euros?|pounds?)\b)",
    re.IGNORECASE,
)
_PHONE = re.compile(r"(?<!\w)(?:\+|00)?\d[\d\s().-]{7,}\d(?!\w)")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_WS = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    """Remove diacritics (``é`` → ``e``) so French lexicons match robustly."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: str, *, max_chars: int = 20_000) -> str:
    """Normalise raw email text into the token stream the models consume.

    Args:
        text: Raw text (subject and/or body).
        max_chars: Truncation limit. It bounds latency on pathological inputs
            such as base64 blobs pasted into a body.

    Returns:
        Lower-cased, entity-masked, punctuation-free text.

    Example:
        >>> normalize_text("URGENT: pay $1,000 at http://evil.io now!")
        'urgent pay __money__ at __url__ now'
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text[:max_chars]).lower()
    text = URL_PATTERN.sub(URL_TOKEN, text)
    text = _EMAIL.sub(EMAIL_TOKEN, text)
    text = _MONEY.sub(MONEY_TOKEN, text)
    text = _PHONE.sub(PHONE_TOKEN, text)
    text = _NUMBER.sub(NUMBER_TOKEN, text)
    text = _NON_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def find_phone_numbers(text: str) -> list[str]:
    """Phone-number-like strings: the hook of callback phishing (TOAD)."""
    return [m.group(0).strip() for m in _PHONE.finditer(text or "")][:20]


def has_money_mention(text: str) -> bool:
    """Whether the text mentions an amount of money."""
    return _MONEY.search(text or "") is not None
