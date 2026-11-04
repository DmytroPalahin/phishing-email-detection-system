"""Rule engine: explainable red flags (indicators of phishing).

The learned model returns a score. Analysts and end users need a *reason*.
Each rule here encodes one well-known phishing technique and returns an
:class:`~phishguard.domain.Indicator` with concrete evidence taken from the email.

Rules also cover signals the model cannot learn from the public corpora:
header spoofing, authentication failures and dangerous attachments. This
defence-in-depth layer can raise a verdict, but it never lowers one.
See :func:`rule_verdict`.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from phishguard.domain import Email, Indicator, Severity, Verdict
from phishguard.features.url import analyze_url
from phishguard.ingestion.html import count_forms
from phishguard.ingestion.urls import DOMAIN_PATTERN, extract_urls, same_site, url_host
from phishguard.text.lexicons import BRANDS, CREDENTIALS, FINANCIAL, THREAT, URGENCY, VISHING
from phishguard.text.normalize import find_phone_numbers, strip_accents

DANGEROUS_EXTENSIONS = frozenset({
    ".exe", ".scr", ".com", ".pif", ".bat", ".cmd", ".js", ".jse", ".vbs", ".vbe", ".wsf",
    ".ps1", ".jar", ".msi", ".hta", ".lnk", ".iso", ".img", ".vhd", ".html", ".htm", ".svg",
    ".docm", ".xlsm", ".pptm", ".one",
})  # fmt: skip
ARCHIVE_EXTENSIONS = frozenset({".zip", ".rar", ".7z", ".gz", ".tar", ".ace", ".cab"})
FREEMAIL_DOMAINS = frozenset({
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.com",
    "gmx.com", "gmx.fr", "yandex.ru", "mail.ru", "proton.me", "icloud.com", "live.com",
    "laposte.net", "orange.fr", "free.fr", "wanadoo.fr", "hotmail.fr", "yahoo.fr",
})  # fmt: skip
_AUTH_FAIL = re.compile(r"\b(spf|dkim|dmarc)\s*=\s*(fail|softfail|permerror)\b", re.IGNORECASE)
_SPF_FAIL = re.compile(r"^\s*(fail|softfail)\b", re.IGNORECASE)
_CALLBACK_CONTEXT = re.compile(
    r"\b(call|contact|phone|dial|appelez|contactez)\b.{0,80}\b"
    r"(invoice|subscription|renewal|refund|charge|order|cancel|facture|abonnement|commande)\b"
    r"|\b(invoice|subscription|renewal|refund|charge|order|facture|abonnement|commande)\b.{0,120}"
    r"\b(call|contact|phone|dial|appelez|contactez)\b",
    re.IGNORECASE | re.DOTALL,
)

_SEVERITY_RANK = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}

Rule = Callable[[Email, str, list[str]], Indicator | None]


def detect_indicators(email: Email) -> list[Indicator]:
    """Run every rule on an email and return indicators, most severe first."""
    text = f"{email.subject}\n{email.analysis_text()}"
    urls = extract_urls(text)
    urls.extend(link.href for link in email.links if link.href.startswith(("http", "www")))
    found = [ind for rule in RULES if (ind := rule(email, text, urls)) is not None]
    return sorted(found, key=lambda i: _SEVERITY_RANK[i.severity], reverse=True)


def rule_verdict(indicators: list[Indicator]) -> Verdict:
    """Verdict implied by rules alone. It is combined with the model verdict via ``max``.

    Two or more HIGH-severity indicators are strong, independent evidence of an
    attack, so they escalate to ``suspicious``. Rules alone never produce
    ``phishing``: quarantine decisions stay with the calibrated model.
    """
    high = sum(i.severity is Severity.HIGH for i in indicators)
    return Verdict.SUSPICIOUS if high >= 2 else Verdict.LEGITIMATE


# ── Content rules ──────────────────────────────────────────────────────────────
def _lexicon_rule(lexicon_name: str, code: str, severity: Severity, description: str) -> Rule:
    lexicon = {lx.name: lx for lx in (URGENCY, FINANCIAL, THREAT)}[lexicon_name]

    def rule(_email: Email, text: str, _urls: list[str]) -> Indicator | None:
        hits = lexicon.find(text)
        if not hits:
            return None
        return Indicator(
            code=code, severity=severity, description=description, evidence=_uniq(hits)
        )

    return rule


def credential_request(email: Email, text: str, urls: list[str]) -> Indicator | None:
    """Requests for passwords or card data, worse when paired with a link or a form."""
    hits = CREDENTIALS.find(text)
    if not hits:
        return None
    has_vector = bool(urls) or count_forms(email.html) > 0
    return Indicator(
        code="CREDENTIAL_REQUEST",
        severity=Severity.HIGH if has_vector else Severity.MEDIUM,
        description="Asks for credentials or payment data"
        + (" and provides a link or form to submit them." if has_vector else "."),
        evidence=_uniq(hits),
    )


def brand_impersonation(email: Email, text: str, _urls: list[str]) -> Indicator | None:
    """A well-known brand is mentioned, but the sender domain does not belong to it."""
    brands = _uniq(BRANDS.find(text))
    domain = (email.sender_domain or "").lower()
    if not brands or not domain:
        return None
    squashed = re.sub(r"[^a-z0-9]", "", domain)
    foreign = [b for b in brands if re.sub(r"[^a-z0-9]", "", strip_accents(b)) not in squashed]
    if len(foreign) < len(brands) or not (CREDENTIALS.count(text) or URGENCY.count(text)):
        return None
    return Indicator(
        code="BRAND_IMPERSONATION",
        severity=Severity.MEDIUM,
        description=f"Mentions {', '.join(foreign[:3])} but is sent from '{domain}'.",
        evidence=foreign[:5],
    )


def callback_phishing(_email: Email, text: str, _urls: list[str]) -> Indicator | None:
    """Telephone-oriented attack delivery (TOAD): a fake invoice with a phone number."""
    phones = find_phone_numbers(text)
    if not phones or not _CALLBACK_CONTEXT.search(text):
        return None
    return Indicator(
        code="CALLBACK_PHISHING",
        severity=Severity.MEDIUM,
        description="Urges the reader to call a phone number about a charge, order or invoice.",
        evidence=phones[:3],
    )


def voice_social_engineering(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """Vishing script markers in voicemail transcripts (OTP requests, gift cards...)."""
    transcript = "\n".join(email.transcripts)
    hits = VISHING.find(transcript)
    if not hits:
        return None
    return Indicator(
        code="VOICE_SOCIAL_ENGINEERING",
        severity=Severity.HIGH,
        description="Voice message uses known vishing scripts (codes, call-backs, payments).",
        evidence=_uniq(hits),
    )


# ── URL rules ──────────────────────────────────────────────────────────────────
def _url_rule(
    code: str, severity: Severity, description: str, predicate: Callable[..., bool]
) -> Rule:
    def rule(_email: Email, _text: str, urls: list[str]) -> Indicator | None:
        bad = [u for u in urls if predicate(analyze_url(u))]
        if not bad:
            return None
        return Indicator(
            code=code, severity=severity, description=description, evidence=_uniq(bad)[:5]
        )

    return rule


def link_text_mismatch(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """Anchor text shows one domain while the link goes to another."""
    evidence = []
    for link in email.links:
        shown = DOMAIN_PATTERN.search(link.text or "")
        if not shown:
            continue
        shown_host = url_host(shown.group(0)).removeprefix("www.")
        target_host = url_host(link.href).removeprefix("www.")
        if shown_host and target_host and not same_site(shown_host, target_host):
            evidence.append(f"shows '{shown_host}' → links to '{target_host}'")
    if not evidence:
        return None
    return Indicator(
        code="LINK_TEXT_MISMATCH",
        severity=Severity.HIGH,
        description="Visible link text does not match the real destination.",
        evidence=evidence[:5],
    )


# ── Header rules ───────────────────────────────────────────────────────────────
def reply_to_mismatch(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """Replies are silently redirected to a different domain."""
    sender, reply = email.sender_domain, email.reply_to_domain
    if not sender or not reply or same_site(sender, reply):
        return None
    return Indicator(
        code="REPLY_TO_MISMATCH",
        severity=Severity.MEDIUM,
        description="Reply-To domain differs from the sender domain.",
        evidence=[f"From: {sender}", f"Reply-To: {reply}"],
    )


def display_name_spoof(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """The display name contains an address or domain that is not the real sender."""
    name, domain = email.sender_display_name.lower(), email.sender_domain
    if not name or not domain:
        return None
    shown = DOMAIN_PATTERN.search(name)
    if shown:
        shown_host = url_host(shown.group(0)).removeprefix("www.")
        if shown_host and not same_site(shown_host, domain):
            return Indicator(
                code="DISPLAY_NAME_SPOOF",
                severity=Severity.HIGH,
                description="Display name shows a different domain than the actual sender.",
                evidence=[f"display name: {email.sender_display_name}", f"sender: {domain}"],
            )
    brands = BRANDS.find(name)
    squashed = re.sub(r"[^a-z0-9]", "", domain)
    if brands and domain in FREEMAIL_DOMAINS:
        return Indicator(
            code="DISPLAY_NAME_SPOOF",
            severity=Severity.HIGH,
            description="Display name claims a brand but the mail comes from a free mailbox.",
            evidence=[f"display name: {email.sender_display_name}", f"sender: {domain}"],
        )
    if brands and all(re.sub(r"[^a-z0-9]", "", b) not in squashed for b in brands):
        return Indicator(
            code="DISPLAY_NAME_SPOOF",
            severity=Severity.MEDIUM,
            description="Display name claims a brand the sender domain does not belong to.",
            evidence=[f"display name: {email.sender_display_name}", f"sender: {domain}"],
        )
    return None


def authentication_failure(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """SPF / DKIM / DMARC failed at the receiving gateway."""
    raw = email.auth_results or ""
    failures = [f"{m.group(1).lower()}={m.group(2).lower()}" for m in _AUTH_FAIL.finditer(raw)]
    if not failures and _SPF_FAIL.match(raw):
        failures = ["spf=" + _SPF_FAIL.match(raw).group(1).lower()]  # type: ignore[union-attr]
    if not failures:
        return None
    return Indicator(
        code="AUTHENTICATION_FAILURE",
        severity=Severity.HIGH,
        description="Sender authentication (SPF/DKIM/DMARC) failed.",
        evidence=_uniq(failures),
    )


# ── Attachment rules ───────────────────────────────────────────────────────────
def dangerous_attachment(email: Email, _text: str, _urls: list[str]) -> Indicator | None:
    """Executable, script, disk-image, HTML-smuggling or macro-enabled attachments."""
    names = [a.filename or a.content_type for a in email.attachments]
    dangerous = [
        n
        for a, n in zip(email.attachments, names, strict=True)
        if a.extension in DANGEROUS_EXTENSIONS
    ]
    archives = [
        n
        for a, n in zip(email.attachments, names, strict=True)
        if a.extension in ARCHIVE_EXTENSIONS
    ]
    if dangerous:
        return Indicator(
            code="DANGEROUS_ATTACHMENT",
            severity=Severity.HIGH,
            description="Attachment type is commonly used to deliver malware or phishing pages.",
            evidence=dangerous[:5],
        )
    if archives:
        return Indicator(
            code="ARCHIVE_ATTACHMENT",
            severity=Severity.LOW,
            description="Archive attachment (often used to evade attachment scanning).",
            evidence=archives[:5],
        )
    return None


def _uniq(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


RULES: tuple[Rule, ...] = (
    _lexicon_rule(
        "urgency", "URGENT_LANGUAGE", Severity.MEDIUM, "Creates a false sense of urgency."
    ),
    _lexicon_rule(
        "threat", "THREAT_LANGUAGE", Severity.MEDIUM, "Threatens account loss or penalties."
    ),
    _lexicon_rule("financial", "FINANCIAL_LURE", Severity.MEDIUM, "Money, prize or payment lure."),
    credential_request,
    brand_impersonation,
    callback_phishing,
    voice_social_engineering,
    _url_rule(
        "IP_ADDRESS_URL", Severity.HIGH, "Link points to a raw IP address.", lambda a: a.is_ip
    ),
    _url_rule(
        "URL_WITH_AT_SYMBOL",
        Severity.HIGH,
        "URL hides its real host after an '@'.",
        lambda a: a.has_at_symbol,
    ),
    _url_rule(
        "PUNYCODE_DOMAIN",
        Severity.HIGH,
        "Internationalised (possibly look-alike) domain.",
        lambda a: a.is_punycode,
    ),
    _url_rule(
        "SHORTENED_URL",
        Severity.MEDIUM,
        "Link destination hidden behind a URL shortener.",
        lambda a: a.is_shortened,
    ),
    _url_rule(
        "SUSPICIOUS_TLD",
        Severity.LOW,
        "Link uses a TLD over-represented in abuse.",
        lambda a: a.suspicious_tld,
    ),
    _url_rule(
        "NONSTANDARD_PORT",
        Severity.MEDIUM,
        "Link uses an unusual network port.",
        lambda a: a.nonstandard_port,
    ),
    link_text_mismatch,
    reply_to_mismatch,
    display_name_spoof,
    authentication_failure,
    dangerous_attachment,
)
