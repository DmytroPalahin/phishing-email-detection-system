"""Parse raw RFC 5322 / MIME messages (``.eml``, ``.mbox``) into :class:`Email`.

Real-world mail is messy: wrong charsets, malformed headers, nested
``message/rfc822`` parts, HTML-only bodies. The parser never raises on bad
content. It degrades gracefully and keeps whatever can be recovered.
"""

from __future__ import annotations

import hashlib
import mailbox
from collections.abc import Iterator
from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser
from pathlib import Path

from phishguard.domain import Attachment, Email
from phishguard.ingestion.html import parse_html

MAX_AUDIO_PAYLOAD_BYTES = 25 * 1024 * 1024
_BODY_TYPES = frozenset({"text/plain", "text/html"})


def parse_email(raw: bytes | str, *, keep_audio: bool = True) -> Email:
    """Parse one raw message.

    Args:
        raw: The full message, headers included.
        keep_audio: Keep audio attachment bytes in memory for speech-to-text.

    Returns:
        The canonical :class:`Email`.
    """
    data = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else raw
    msg = BytesParser(policy=policy.default).parsebytes(data)
    return _from_message(msg, keep_audio=keep_audio)


def parse_eml(path: str | Path, *, keep_audio: bool = True) -> Email:
    """Parse an ``.eml`` file."""
    return parse_email(Path(path).read_bytes(), keep_audio=keep_audio)


def iter_mbox(path: str | Path, *, keep_audio: bool = False) -> Iterator[Email]:
    """Stream the messages of an ``.mbox`` file."""
    box = mailbox.mbox(Path(path), create=False)
    try:
        for message in box:
            yield parse_email(message.as_bytes(), keep_audio=keep_audio)
    finally:
        box.close()


def _from_message(msg: Message, *, keep_audio: bool) -> Email:
    text_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[Attachment] = []

    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        disposition = part.get_content_disposition()
        filename = _safe(part.get_filename)
        if disposition == "attachment" or (filename and ctype not in _BODY_TYPES):
            attachments.append(_attachment(part, ctype, filename, keep_audio=keep_audio))
        elif ctype == "text/plain":
            text_parts.append(_text(part))
        elif ctype == "text/html":
            html_parts.append(_text(part))

    html = "\n".join(p for p in html_parts if p) or None
    body = "\n".join(p for p in text_parts if p).strip()
    links = []
    if html:
        html_text, links = parse_html(html)
        body = body or html_text

    auth = _header(msg, "Authentication-Results") or _header(msg, "Received-SPF")
    recipients = [r for r in (_header(msg, "To"), _header(msg, "Cc")) if r]
    return Email(
        message_id=_header(msg, "Message-ID"),
        subject=_header(msg, "Subject") or "",
        sender=_header(msg, "From"),
        reply_to=_header(msg, "Reply-To"),
        return_path=_header(msg, "Return-Path"),
        recipients=recipients,
        date=_header(msg, "Date"),
        body=body,
        html=html,
        links=links,
        attachments=attachments,
        auth_results=auth,
    )


def _attachment(part: Message, ctype: str, filename: str | None, *, keep_audio: bool) -> Attachment:
    payload = part.get_payload(decode=True)
    data = payload if isinstance(payload, bytes) else b""
    att = Attachment(
        filename=filename,
        content_type=ctype,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest() if data else None,
    )
    if keep_audio and att.is_audio and 0 < len(data) <= MAX_AUDIO_PAYLOAD_BYTES:
        att.payload = data
    return att


def _text(part: Message) -> str:
    """Decode a text part, falling back to a lenient decode on bad charsets."""
    if isinstance(part, EmailMessage):
        try:
            content = part.get_content()
            if isinstance(content, str):
                return content
        except (LookupError, UnicodeError, AssertionError):
            pass
    payload = part.get_payload(decode=True)
    if not isinstance(payload, bytes):
        return str(part.get_payload() or "")
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _header(msg: Message, name: str) -> str | None:
    """Read a header without ever raising on malformed values."""
    try:
        value = msg.get(name)
    except Exception:  # noqa: BLE001 - malformed headers must not break ingestion
        raw = msg.get_all(name, failobj=[]) if hasattr(msg, "get_all") else []
        value = raw[0] if raw else None
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _safe(getter: object) -> str | None:
    try:
        value = getter()  # type: ignore[operator]
    except Exception:  # noqa: BLE001
        return None
    return str(value) if value else None
