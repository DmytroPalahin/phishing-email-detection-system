from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from phishguard.api import create_app
from phishguard.service import AnalysisService
from phishguard.settings import Settings
from tests.helpers import SAMPLES, FakeTranscriber, build_eml, wav_bytes

PHISH = {
    "subject": "Urgent: verify your account",
    "sender": "PayPal Security <security@paypa1-support.top>",
    "body": "Your account will be suspended within 24 hours. Verify at http://198.51.100.7/login",
}


@pytest.fixture
def client(service: AnalysisService, tmp_path: Path) -> TestClient:
    settings = Settings(model_dir=tmp_path / "unused", index_dir=None)
    with TestClient(create_app(settings, service)) as c:
        yield c


def test_ops_endpoints(client: TestClient) -> None:
    assert client.get("/health").json() == {
        "status": "ok", "model": None, "model_version": None, "semantic_index": False, "speech_to_text": False,
    }  # fmt: skip
    ready = client.get("/ready").json()
    assert ready["status"] == "ready" and ready["semantic_index"] is True
    card = client.get("/v1/model").json()
    assert "training_config" not in card and card["artifact_sha256"]
    assert "openapi" in client.get("/openapi.json").json()


def test_analyze_json(client: TestClient) -> None:
    r = client.post("/v1/analyze", json=PHISH)
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "phishing"
    assert body["contributions"] and body["similar"] and body["semantic_score"] is not None
    assert r.headers["x-request-id"] and float(r.headers["x-process-time-ms"]) > 0
    lean = client.post("/v1/analyze?explain=false&similar=false", json=PHISH).json()
    assert lean["contributions"] == [] and lean["similar"] == []


def test_analyze_html_and_validation(client: TestClient) -> None:
    html = {
        "subject": "Hi",
        "html": '<p>Login <a href="http://evil.io/x">https://www.paypal.com</a></p>',
    }
    body = client.post("/v1/analyze", json=html).json()
    assert "LINK_TEXT_MISMATCH" in {i["code"] for i in body["indicators"]}
    assert client.post("/v1/analyze", json={"unknown": 1}).status_code == 422


def test_batch(client: TestClient) -> None:
    r = client.post(
        "/v1/analyze/batch",
        json={"emails": [PHISH, {"subject": "lunch", "body": "Team lunch on Friday"}]},
    )
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    too_many = {"emails": [PHISH] * 101}
    assert client.post("/v1/analyze/batch", json=too_many).status_code == 422


def test_raw_and_eml_upload(client: TestClient) -> None:
    raw = (SAMPLES / "phishing_paypal.eml").read_bytes()
    r = client.post("/v1/analyze/raw", content=raw, headers={"content-type": "message/rfc822"})
    assert r.status_code == 200
    assert {"LINK_TEXT_MISMATCH", "AUTHENTICATION_FAILURE"} <= {
        i["code"] for i in r.json()["indicators"]
    }
    assert client.post("/v1/analyze/raw", content=b"  ").status_code == 422
    files = {"file": ("legit.eml", (SAMPLES / "legit_meeting.eml").read_bytes(), "message/rfc822")}
    r = client.post("/v1/analyze/eml", files=files)
    # The synthetic test model is not expected to be accurate on real mail: check the contract only.
    assert r.status_code == 200 and r.json()["verdict"] in {"legitimate", "suspicious", "phishing"}


def test_search(client: TestClient) -> None:
    r = client.post("/v1/search", json={"text": "your package delivery fee card number", "k": 2})
    assert r.status_code == 200 and len(r.json()["results"]) == 2
    assert client.post("/v1/search", json={"text": "x"}).status_code == 422


def test_audio_disabled_returns_501(client: TestClient) -> None:
    files = {"file": ("vm.wav", wav_bytes(), "audio/wav")}
    assert client.post("/v1/analyze/audio", files=files).status_code == 501


def test_audio_with_transcriber(service: AnalysisService, tmp_path: Path) -> None:
    svc = AnalysisService(service.detector, service.index, FakeTranscriber(), similar_k=2)
    with TestClient(create_app(Settings(model_dir=tmp_path, index_dir=None), svc)) as client:
        r = client.post("/v1/analyze/audio", files={"file": ("vm.wav", wav_bytes(), "audio/wav")})
        assert r.status_code == 200
        body = r.json()
        assert "verification code" in body["transcript"]["text"]
        assert "VOICE_SOCIAL_ENGINEERING" in {i["code"] for i in body["prediction"]["indicators"]}
        # Voicemail attached to an email is transcribed too.
        raw = build_eml(
            subject="New voicemail",
            text="You have a new voice message.",
            attachments=[("vm.wav", "audio/wav", wav_bytes())],
        )
        pred = client.post("/v1/analyze/raw", content=raw).json()
        assert pred["transcripts"]


def test_api_key_and_metrics(service: AnalysisService, tmp_path: Path) -> None:
    settings = Settings(
        model_dir=tmp_path, index_dir=None, api_key=SecretStr("s3cret"), max_request_bytes=2_000
    )
    with TestClient(create_app(settings, service)) as client:
        assert client.post("/v1/analyze", json=PHISH).status_code == 401
        ok = client.post("/v1/analyze", json=PHISH, headers={"x-api-key": "s3cret"})
        assert ok.status_code == 200
        assert client.get("/health").status_code == 200
        big = {"subject": "x", "body": "a" * 5_000}
        assert (
            client.post("/v1/analyze", json=big, headers={"x-api-key": "s3cret"}).status_code == 413
        )

        def chunks():  # no Content-Length header: the endpoint itself must enforce the limit
            yield b"Subject: x\r\n\r\n"
            yield b"a" * 5_000

        chunked = client.post("/v1/analyze/raw", content=chunks(), headers={"x-api-key": "s3cret"})
        assert chunked.status_code == 413
        metrics = client.get("/metrics").text
        assert 'phishguard_verdicts_total{channel="json",verdict="phishing"} 1.0' in metrics
        assert "phishguard_request_seconds_bucket" in metrics


def test_not_ready_without_model(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(model_dir=tmp_path / "missing", index_dir=None))) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/v1/analyze", json=PHISH).status_code == 503


def test_service_loads_from_settings(training_run, tmp_path: Path) -> None:
    result, _ = training_run
    settings = Settings(model_dir=Path(result.artifact_dir), index_dir=Path(result.index_dir))
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").json()["semantic_index"] is True
