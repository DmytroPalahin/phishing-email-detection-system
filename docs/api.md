# 🔌 REST API

Start it with `uv run phishguard serve` (or `docker compose up`). Interactive docs:
**`/docs`** (Swagger UI) and **`/redoc`**. Machine-readable schema: `/openapi.json`.

## Authentication

If `PHISHGUARD_API_KEY` is set, every `/v1/*` endpoint requires an `X-API-Key` header,
compared in constant time. Probes (`/health`, `/ready`, `/metrics`) stay open for the orchestrator.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/health` | – | Liveness: `{"status": "ok"}` |
| `GET` | `/ready` | – | Readiness: 200 with model info, or **503** while no model is loaded |
| `GET` | `/metrics` | – | Prometheus metrics |
| `GET` | `/v1/model` | – | Model card: metrics, thresholds, data fingerprint, SHA-256, limitations |
| `POST` | `/v1/analyze` | `EmailIn` JSON | `Prediction` (`?explain=false&similar=false` for a lean answer) |
| `POST` | `/v1/analyze/batch` | `{"emails": [EmailIn, ...]}` | `{"predictions": [...]}` (≤ `PHISHGUARD_MAX_BATCH_SIZE`) |
| `POST` | `/v1/analyze/raw` | raw RFC 5322 (`message/rfc822`) | `Prediction` |
| `POST` | `/v1/analyze/eml` | multipart file | `Prediction` |
| `POST` | `/v1/analyze/audio` | multipart audio file | `{"transcript": ..., "prediction": ...}`, or **501** if STT is disabled |
| `POST` | `/v1/search` | `{"text": "...", "k": 5}` | `{"results": [SimilarEmail, ...]}` |

## Example

```bash
curl -s localhost:8000/v1/analyze -H 'content-type: application/json' -d '{
  "sender": "PayPal Security <security@paypa1-support.top>",
  "reply_to": "billing@protonmail.com",
  "subject": "Urgent: verify your account",
  "body": "Your account will be suspended within 24 hours. Verify at http://198.51.100.7/login",
  "auth_results": "mx.example.com; spf=fail; dkim=none; dmarc=fail"
}'
```

Real response from the v1.0.0 champion, with lists shortened to their first items:

```jsonc
{
  "verdict": "phishing",                // legitimate | suspicious | phishing
  "score": 0.99954,                     // model probability
  "model_verdict": "phishing",          // from the score alone, before rules
  "thresholds": {"suspicious": 0.149295, "phishing": 0.589498},
  "indicators": [
    {"code": "CREDENTIAL_REQUEST", "severity": "high",
     "description": "Asks for credentials or payment data and provides a link or form to submit them.",
     "evidence": ["verify your account", "login"]},
    {"code": "IP_ADDRESS_URL", "severity": "high", "evidence": ["http://198.51.100.7/login"]},
    {"code": "AUTHENTICATION_FAILURE", "severity": "high", "evidence": ["spf=fail", "dmarc=fail"]}
    // ... URGENT_LANGUAGE, THREAT_LANGUAGE, REPLY_TO_MISMATCH, DISPLAY_NAME_SPOOF, ...
  ],
  "contributions": [                    // log-odds, positive = more phishing
    {"feature": "signal: url_ip_count", "weight": 4.5253},
    {"feature": "signal: log_words", "weight": 2.6402},
    {"feature": "signal: url_max_subdomain_depth", "weight": -2.307}
  ],
  "similar": [                          // nearest labelled training emails
    {"id": "2719da86e02d4abf", "score": 0.8015, "label": 0, "source": "ceas_08", "subject": "termination"},
    {"id": "9600fc0093378747", "score": 0.77, "label": 1, "source": "nazario", "subject": "Message From Administrator"}
  ],
  "semantic_score": 0.791,              // similarity-weighted share of malicious neighbours
  "transcripts": [],
  "model_name": "phishguard-ensemble",
  "model_version": "1.0.0+202611041705"
}
```

Neighbours are evidence, not verdicts. Here the closest one is a *legitimate* CEAS email, so the
kNN score (0.79) is less certain than the model (0.9995). That disagreement is visible to the analyst.

Attributions for dense `signal:` features are relative to the average training email, because
the features are standardised. A negative weight on a feature with value 0 means "less of this
than usual".

## Status codes

| Code | When |
|---|---|
| 401 | Missing or invalid `X-API-Key` |
| 413 | Body larger than `PHISHGUARD_MAX_REQUEST_BYTES` (5 MiB by default) |
| 422 | Validation error (unknown field, empty message, batch too large) |
| 501 | Optional feature disabled (STT, semantic index) |
| 503 | No model loaded yet (readiness probe fails) |

## Observability

Every response carries `x-request-id` (propagated if the caller sends one) and
`x-process-time-ms`. `/metrics` exposes:

* `phishguard_http_requests_total{method,route,status}`
* `phishguard_request_seconds_bucket{route}` (latency histogram)
* `phishguard_verdicts_total{verdict,channel}`, whose verdict mix over time is a cheap drift signal.
