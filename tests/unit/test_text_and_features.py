from __future__ import annotations

import pandas as pd
import pytest

from phishguard.domain import Email, Link
from phishguard.features import (
    NUMERIC_FEATURES,
    EmailPreprocessor,
    aggregate_url_features,
    analyze_url,
    emails_to_frame,
)
from phishguard.features.extractor import count_link_mismatches
from phishguard.text.lexicons import CREDENTIALS, URGENCY, VISHING
from phishguard.text.normalize import (
    find_phone_numbers,
    has_money_mention,
    normalize_text,
    strip_accents,
)


class TestNormalize:
    def test_masks_entities_and_punctuation(self) -> None:
        out = normalize_text("URGENT: pay $1,000 to bob@x.com at http://evil.io now!")
        assert out == "urgent pay __money__ to __email__ at __url__ now"

    def test_removes_corpus_tokenisation_artefacts(self) -> None:
        assert normalize_text("hello , world . see attached file : a . xls") == normalize_text(
            "hello, world. see attached file: a.xls"
        )

    def test_empty_and_truncation(self) -> None:
        assert normalize_text("") == ""
        assert len(normalize_text("a " * 10_000, max_chars=100)) <= 100

    def test_phone_and_money(self) -> None:
        assert find_phone_numbers("call +33 1 84 88 12 34 now") == ["+33 1 84 88 12 34"]
        assert has_money_mention("only 399,99 euros")
        assert not has_money_mention("see you at 10")

    def test_strip_accents(self) -> None:
        assert strip_accents("Vérifiez immédiatement") == "Verifiez immediatement"


class TestLexicons:
    def test_bilingual_matching_is_accent_insensitive(self) -> None:
        assert URGENCY.find("Agissez IMMÉDIATEMENT, sous 24 heures") == [
            "immediatement",
            "sous 24 heures",
        ]
        assert CREDENTIALS.count("Confirmez votre mot de passe") == 1

    def test_word_boundaries(self) -> None:
        assert URGENCY.count("insurgent") == 0

    def test_multiword_phrases_tolerate_whitespace(self) -> None:
        assert VISHING.count("please press\n1 to continue") == 1
        # Evidence is normalised so that line-wrapped duplicates collapse.
        assert VISHING.find("press\n  1 or press 1") == ["press 1", "press 1"]


class TestUrlFeatures:
    @pytest.mark.parametrize(
        ("url", "attr"),
        [
            ("http://198.51.100.7/login", "is_ip"),
            ("https://bit.ly/abc", "is_shortened"),
            ("http://xn--pypal-4ve.com", "is_punycode"),
            ("http://paypal.com@evil.io/", "has_at_symbol"),
            ("http://a.b.c.d.example.xyz", "suspicious_tld"),
            ("http://example.com:8080/x", "nonstandard_port"),
        ],
    )
    def test_risk_properties(self, url: str, attr: str) -> None:
        assert getattr(analyze_url(url), attr) is True

    def test_benign_url(self) -> None:
        a = analyze_url("https://www.example.com/docs")
        assert (a.is_ip, a.is_shortened, a.is_punycode, a.uses_https, a.tld) == (
            False,
            False,
            False,
            True,
            "com",
        )
        assert a.subdomain_depth == 1

    def test_aggregate(self) -> None:
        feats = aggregate_url_features(["https://bit.ly/x", "http://1.2.3.4/login"])
        assert feats["url_count"] == 2
        assert feats["url_shortened_count"] == 1
        assert feats["url_ip_count"] == 1
        assert feats["url_https_ratio"] == 0.5
        assert aggregate_url_features([])["url_count"] == 0


class TestPreprocessor:
    def test_output_schema(self) -> None:
        frame = emails_to_frame([Email(subject="Hi", body="Visit https://bit.ly/x NOW!!!")])
        out = EmailPreprocessor().fit(frame).transform(frame)
        assert list(out.columns) == ["text", *NUMERIC_FEATURES]
        assert out.loc[0, "url_shortened_count"] == 1
        assert out.loc[0, "text"] == "hi visit __url__ now"

    def test_html_in_body_is_detected_and_parsed(self) -> None:
        body = (
            '<html><body><a href="http://evil.io/x">www.paypal.com</a><form></form></body></html>'
        )
        out = EmailPreprocessor().transform(
            pd.DataFrame({"subject": ["s"], "body": [body], "html": [""]})
        )
        assert out.loc[0, "has_html"] == 1
        assert out.loc[0, "html_form_count"] == 1
        assert out.loc[0, "link_text_mismatch"] == 1

    def test_parallel_matches_serial(self) -> None:
        frame = emails_to_frame(
            [Email(subject=f"s{i}", body=f"body {i} http://x{i}.com") for i in range(2_100)]
        )
        serial = EmailPreprocessor(n_jobs=1).transform(frame)
        parallel = EmailPreprocessor(n_jobs=2).transform(frame)
        pd.testing.assert_frame_equal(serial, parallel)

    def test_missing_columns_are_tolerated(self) -> None:
        out = EmailPreprocessor().transform(pd.DataFrame({"body": ["hello"]}))
        assert out.loc[0, "text"] == "hello"

    def test_feature_names(self) -> None:
        assert EmailPreprocessor().get_feature_names_out()[0] == "text"

    def test_link_mismatch(self) -> None:
        links = [
            Link(href="http://evil.io", text="https://paypal.com"),
            Link(href="https://paypal.com/a", text="paypal.com"),
        ]
        assert count_link_mismatches(links) == 1

    def test_transcripts_are_part_of_analysis_text(self) -> None:
        email = Email(body="see attachment", transcripts=["press 1 now"])
        frame = emails_to_frame([email])
        assert "press 1 now" in frame.loc[0, "body"]
