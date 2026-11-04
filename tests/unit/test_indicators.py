from __future__ import annotations

import pytest

from phishguard.detection import detect_indicators, rule_verdict
from phishguard.domain import Attachment, Email, Indicator, Link, Severity, Verdict
from phishguard.ingestion import parse_eml
from tests.helpers import SAMPLES


def codes(email: Email) -> set[str]:
    return {i.code for i in detect_indicators(email)}


@pytest.mark.parametrize(
    ("email", "expected"),
    [
        (Email(body="Act now, this is urgent"), "URGENT_LANGUAGE"),
        (Email(body="Your account has been suspended due to unusual activity"), "THREAT_LANGUAGE"),
        (Email(body="You have won the lottery, claim your prize"), "FINANCIAL_LURE"),
        (Email(body="Verify your account at http://x.io"), "CREDENTIAL_REQUEST"),
        (Email(body="go to http://203.0.113.9/a"), "IP_ADDRESS_URL"),
        (Email(body="go to http://paypal.com@evil.io/a"), "URL_WITH_AT_SYMBOL"),
        (Email(body="go to http://xn--pypal-4ve.com/a"), "PUNYCODE_DOMAIN"),
        (Email(body="go to https://bit.ly/abc"), "SHORTENED_URL"),
        (Email(body="go to http://win.prize.xyz/a"), "SUSPICIOUS_TLD"),
        (Email(body="go to http://site.com:8081/a"), "NONSTANDARD_PORT"),
        (
            Email(links=[Link(href="http://evil.io/x", text="https://www.paypal.com")]),
            "LINK_TEXT_MISMATCH",
        ),
        (Email(sender="a@acme.com", reply_to="b@other.net"), "REPLY_TO_MISMATCH"),
        (Email(sender='"support@paypal.com" <x@evil.io>'), "DISPLAY_NAME_SPOOF"),
        (Email(sender="PayPal Service <x@gmail.com>"), "DISPLAY_NAME_SPOOF"),
        (Email(sender="Amazon Billing <x@billing-center.io>"), "DISPLAY_NAME_SPOOF"),
        (Email(auth_results="mx; spf=fail; dkim=pass; dmarc=fail"), "AUTHENTICATION_FAILURE"),
        (Email(auth_results="softfail (domain does not designate)"), "AUTHENTICATION_FAILURE"),
        (Email(attachments=[Attachment(filename="invoice.pdf.exe")]), "DANGEROUS_ATTACHMENT"),
        (Email(attachments=[Attachment(filename="docs.zip")]), "ARCHIVE_ATTACHMENT"),
        (
            Email(body="Your subscription renewal was charged. Call +1 888 555 0199 to cancel."),
            "CALLBACK_PHISHING",
        ),
        (Email(transcripts=["please read me the verification code"]), "VOICE_SOCIAL_ENGINEERING"),
        (
            Email(
                sender="Security <alerts@secure-mail.io>",
                body="Your PayPal password must be updated urgently",
            ),
            "BRAND_IMPERSONATION",
        ),
    ],
)
def test_rule_fires(email: Email, expected: str) -> None:
    assert expected in codes(email)


def test_benign_email_has_no_high_indicators() -> None:
    email = parse_eml(SAMPLES / "legit_meeting.eml")
    assert not [i for i in detect_indicators(email) if i.severity is Severity.HIGH]


def test_brand_from_own_domain_is_not_impersonation() -> None:
    email = Email(
        sender="PayPal <service@paypal.com>",
        body="Your PayPal password was changed. Log in to review.",
    )
    assert "BRAND_IMPERSONATION" not in codes(email)
    assert "DISPLAY_NAME_SPOOF" not in codes(email)


def test_sample_phishing_email() -> None:
    found = codes(parse_eml(SAMPLES / "phishing_paypal.eml"))
    assert {
        "LINK_TEXT_MISMATCH",
        "IP_ADDRESS_URL",
        "AUTHENTICATION_FAILURE",
        "REPLY_TO_MISMATCH",
    } <= found


def test_sample_french_callback_scam() -> None:
    assert "CALLBACK_PHISHING" in codes(parse_eml(SAMPLES / "callback_invoice_fr.eml"))


def test_sorted_by_severity() -> None:
    inds = detect_indicators(Email(body="urgent: http://203.0.113.9/a"))
    assert inds[0].severity is Severity.HIGH


def test_rule_verdict() -> None:
    high = Indicator(code="X", severity=Severity.HIGH, description="")
    low = Indicator(code="Y", severity=Severity.LOW, description="")
    assert rule_verdict([high]) is Verdict.LEGITIMATE
    assert rule_verdict([high, high, low]) is Verdict.SUSPICIOUS
