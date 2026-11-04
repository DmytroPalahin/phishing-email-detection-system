# 🎙️ Speech-to-Text: voicemail phishing and vishing

Phishing is moving to voice. Two patterns are handled:

| Pattern | Example | How PhishGuard sees it |
|---|---|---|
| **Voicemail phishing** | Email *"You have a new voice message"* with `message.wav` attached | Audio attachment → STT → transcript appended to `Email.transcripts` → normal pipeline |
| **Vishing / call recording** | "Fraud department" asks for the SMS code | `POST /v1/analyze/audio` or `phishguard transcribe call.wav` |

## Pipeline

```mermaid
flowchart LR
    A[audio bytes<br/>wav · mp3 · m4a · ogg] --> V[VAD<br/>Silero, skips silence]
    V --> W[Whisper encoder-decoder<br/>CTranslate2 int8]
    W --> T[Transcript<br/>text · language · segments]
    T --> E[Email.transcripts]
    E --> P[same NLP pipeline<br/>+ VOICE_SOCIAL_ENGINEERING rule]
```

* **Backend**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper), a CTranslate2
  re-implementation of OpenAI Whisper. With int8 quantisation on CPU it runs about 4× faster
  than the reference implementation, with the same accuracy.
* **Language identification is automatic.** French and English voicemails both work.
* **Pluggable**: anything implementing `Transcriber.transcribe(audio) -> Transcript` works.
  That includes a cloud STT API, or transcripts already produced by a call-centre or
  callbot platform.

## Usage

```bash
uv sync --extra stt
# macOS: synthesise a test voicemail with the built-in TTS
say -o /tmp/vm.aiff "Hello, this is your bank's fraud department. To secure your account, please read me the verification code we just sent you."
uv run phishguard transcribe /tmp/vm.aiff --stt-model base
```

API (enable with `PHISHGUARD_STT_ENABLED=true`, model size via `PHISHGUARD_STT_MODEL`):

```bash
curl -s localhost:8000/v1/analyze/audio -F file=@/tmp/vm.aiff | jq '.transcript.text, .prediction.verdict'
```

## Vishing indicators

The `VOICE_SOCIAL_ENGINEERING` rule (HIGH severity) fires on known script markers in
transcripts. The phrases are bilingual EN/FR: *one-time code*, *verification code*,
*read me the code*, *gift cards*, *remote access*, *AnyDesk/TeamViewer*, *stay on the line*,
*appuyez sur*, *code de vérification*, *ne raccrochez pas*, *conseiller bancaire*...

Email-borne **callback phishing** (TOAD: a fake invoice with a phone number) is covered by
the `CALLBACK_PHISHING` rule, which pairs a phone number with a payment context.

## Limitations and next steps

* The text model was trained on **written** email. Transcripts are out of domain:
  disfluencies, no punctuation, ASR errors. Rules carry most of the signal for voice today.
* STT quality drops on narrow-band telephone audio (8 kHz) and with background noise.
  Evaluate word error rate (WER) on your own call data before production.
* Next: fine-tune on labelled call transcripts, add speaker diarisation, and score intents
  per segment (*greeting → pretext → request for code*).
