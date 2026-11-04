from __future__ import annotations

import mailbox
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from phishguard.ingestion import (
    extract_urls,
    iter_mbox,
    looks_like_html,
    parse_email,
    parse_eml,
    parse_html,
)
from phishguard.ingestion.urls import normalize_url, refang, same_site, url_host
from tests.helpers import SAMPLES, build_eml, wav_bytes


class TestUrls:
    def test_extracts_and_deduplicates_in_order(self) -> None:
        text = "Go to https://a.com/x, then www.b.org/y. Again https://a.com/x!"
        assert extract_urls(text) == ["https://a.com/x", "http://www.b.org/y"]

    def test_refangs_defanged_urls(self) -> None:
        assert extract_urls("see hxxps://evil[.]com/login") == ["https://evil.com/login"]
        assert refang("hxxp://a[.]b(.)c") == "http://a.b.c"

    def test_normalize_strips_trailing_punctuation(self) -> None:
        assert normalize_url("https://x.io/path).") == "https://x.io/path"

    def test_url_host(self) -> None:
        assert url_host("https://user@Login.Example.COM:8443/a") == "login.example.com"
        assert url_host("not a url") == ""

    def test_same_site(self) -> None:
        assert same_site("www.paypal.com", "paypal.com")
        assert same_site("mail.paypal.com", "paypal.com")
        assert not same_site("paypal.com.evil.io", "paypal.com")

    @given(st.text(max_size=500))
    def test_extract_never_raises(self, text: str) -> None:
        for url in extract_urls(text):
            assert url.lower().startswith(("http", "ftp"))


class TestHtml:
    def test_parse_html_text_and_links(self) -> None:
        html = (
            "<html><head><style>p{}</style></head><body><p>Hello <b>you</b></p>"
            '<a href="http://evil.io/x">https://paypal.com</a><a href="#top">top</a>'
            "<script>alert(1)</script></body></html>"
        )
        text, links = parse_html(html)
        assert "Hello you" in text
        assert "alert" not in text
        assert [(lk.href, lk.text) for lk in links] == [("http://evil.io/x", "https://paypal.com")]

    def test_looks_like_html(self) -> None:
        assert looks_like_html("<div>hi</div>")
        assert not looks_like_html("plain text with 3 < 4")


class TestMime:
    def test_plain_message(self) -> None:
        email = parse_email(build_eml(subject="Hi", text="Body here"))
        assert email.subject == "Hi"
        assert email.body.strip() == "Body here"
        assert email.sender_domain == "example.com"
        assert email.message_id == "<test@example.com>"

    def test_html_only_message_is_converted(self) -> None:
        raw = build_eml(text=None, html='<p>Click <a href="http://x.io">here</a></p>')
        email = parse_email(raw)
        assert "Click" in email.body
        assert email.links[0].href == "http://x.io"
        assert email.html is not None

    def test_attachments_and_audio_payload(self) -> None:
        raw = build_eml(
            attachments=[
                ("invoice.exe", "application/octet-stream", b"MZ..."),
                ("vm.wav", "audio/wav", wav_bytes()),
            ]
        )
        email = parse_email(raw)
        names = {a.filename: a for a in email.attachments}
        assert names["invoice.exe"].extension == ".exe"
        assert names["invoice.exe"].payload is None
        assert names["vm.wav"].is_audio and names["vm.wav"].payload
        assert names["vm.wav"].sha256 and len(names["vm.wav"].sha256) == 64

    def test_audio_payload_dropped_when_not_requested(self) -> None:
        raw = build_eml(attachments=[("vm.wav", "audio/wav", wav_bytes())])
        assert parse_email(raw, keep_audio=False).attachments[0].payload is None

    def test_bad_charset_does_not_raise(self) -> None:
        raw = (
            b"From: a@b.com\r\nSubject: x\r\nContent-Type: text/plain; charset=unknown-8bit\r\n\r\n"
            b"caf\xe9 au lait"
        )
        assert "caf" in parse_email(raw).body

    def test_accepts_str_and_auth_header(self) -> None:
        raw = build_eml(headers={"Authentication-Results": "mx; spf=fail"}).decode()
        assert parse_email(raw).auth_results == "mx; spf=fail"

    def test_sample_files(self) -> None:
        email = parse_eml(SAMPLES / "phishing_paypal.eml")
        assert email.reply_to_domain == "protonmail.com"
        assert email.links and email.links[0].href.startswith("http://198.51.100.7")

    def test_mbox(self, tmp_path: Path) -> None:
        path = tmp_path / "box.mbox"
        box = mailbox.mbox(path)
        for i in range(3):
            box.add(build_eml(subject=f"m{i}"))
        box.flush()
        box.close()
        assert [e.subject for e in iter_mbox(path)] == ["m0", "m1", "m2"]
