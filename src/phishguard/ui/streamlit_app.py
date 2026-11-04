"""Analyst console (Streamlit). It is a thin client of the REST API.

Run with ``uv run --extra ui phishguard ui`` (API must be running on
``PHISHGUARD_API_URL``, default ``http://localhost:8000``).
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st  # pyright: ignore[reportMissingImports]

API_URL = os.environ.get("PHISHGUARD_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("PHISHGUARD_API_KEY")
HEADERS = {"x-api-key": API_KEY} if API_KEY else {}

VERDICT_COLOR = {"legitimate": "green", "suspicious": "orange", "phishing": "red"}
SEVERITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🔵"}

EXAMPLE = {
    "subject": "Action required: your Microsoft 365 password expires today",
    "sender": "Microsoft 365 <it-support@gmail.com>",
    "body": (
        "Your password expires today. Log in within 24 hours at "
        "http://198.51.100.23/owa/reset to keep your account, or it will be suspended."
    ),
}


def call(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """Call the API and surface errors in the UI."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=60, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(f"API error: {exc}")
        st.stop()
        raise RuntimeError("unreachable") from exc


def render(prediction: dict[str, Any]) -> None:
    """Show verdict, indicators, attributions and neighbours."""
    verdict = prediction["verdict"]
    col1, col2, col3 = st.columns(3)
    col1.markdown(f"### :{VERDICT_COLOR[verdict]}[{verdict.upper()}]")
    col2.metric("Phishing score", f"{prediction['score']:.3f}")
    semantic = prediction.get("semantic_score")
    col3.metric("Semantic kNN", "n/a" if semantic is None else f"{semantic:.2f}")
    th = prediction["thresholds"]
    st.caption(
        f"Thresholds: suspicious > {th['suspicious']:.3f}, phishing > {th['phishing']:.3f} · "
        f"model {prediction['model_name']} {prediction['model_version']}"
    )
    for text in prediction.get("transcripts", []):
        st.info(f"🎙️ Transcript: {text}")

    left, right = st.columns(2)
    with left:
        st.subheader("Indicators")
        if not prediction["indicators"]:
            st.write("No rule fired.")
        for ind in prediction["indicators"]:
            icon = SEVERITY_ICON[ind["severity"]]
            with st.expander(f"{icon} {ind['code']}: {ind['description']}"):
                for ev in ind["evidence"]:
                    st.code(ev, language=None)
    with right:
        st.subheader("Why the model thinks so")
        if prediction["contributions"]:
            st.bar_chart(
                {c["feature"]: c["weight"] for c in prediction["contributions"]}, horizontal=True
            )
    if prediction["similar"]:
        st.subheader("Nearest labelled emails (semantic search)")
        st.dataframe(prediction["similar"], use_container_width=True, hide_index=True)


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")
    st.title("🛡️ PhishGuard: analyst console")
    ready = call("GET", "/ready")
    st.sidebar.success(f"Model: {ready.get('model')} ({ready.get('model_version')})")
    st.sidebar.write(f"Semantic index: {'✅' if ready.get('semantic_index') else '❌'}")
    st.sidebar.write(f"Speech-to-text: {'✅' if ready.get('speech_to_text') else '❌'}")

    tab_form, tab_eml, tab_audio, tab_search = st.tabs(
        ["✉️ Paste email", "📎 Upload .eml", "🎙️ Voice message", "🔎 Semantic search"]
    )
    with tab_form, st.form("email"):
        sender = st.text_input("From", EXAMPLE["sender"])
        subject = st.text_input("Subject", EXAMPLE["subject"])
        body = st.text_area("Body", EXAMPLE["body"], height=200)
        if st.form_submit_button("Analyse", type="primary"):
            render(
                call(
                    "POST", "/v1/analyze", json={"sender": sender, "subject": subject, "body": body}
                )
            )
    with tab_eml:
        upload = st.file_uploader("RFC 5322 message", type=["eml"])
        if upload is not None:
            render(
                call("POST", "/v1/analyze/eml", files={"file": (upload.name, upload.getvalue())})
            )
    with tab_audio:
        audio = st.file_uploader("Voicemail / call recording", type=["wav", "mp3", "m4a", "ogg"])
        if audio is not None:
            result = call(
                "POST", "/v1/analyze/audio", files={"file": (audio.name, audio.getvalue())}
            )
            render(result["prediction"])
    with tab_search:
        query = st.text_input(
            "Describe an email or paste a fragment", "your parcel is waiting, pay the delivery fee"
        )
        k = st.slider("Results", 1, 20, 5)
        if st.button("Search"):
            st.dataframe(
                call("POST", "/v1/search", json={"text": query, "k": k})["results"],
                use_container_width=True,
                hide_index=True,
            )


main()
