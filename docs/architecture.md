# 🏗️ Architecture

PhishGuard is a **layered, single-artifact** system. Unstructured input (MIME email, HTML,
voice) is normalised into one typed domain object at the edge. From there, independent
components score it, explain it and put it in context.

```mermaid
flowchart LR
    subgraph EDGE["① Ingestion: unstructured data"]
        EML[".eml · .mbox · raw RFC 5322 · JSON"] --> MIME["MIME parser<br/>headers · text · HTML→text · links · attachments"]
        AUDIO["🎙️ voicemail / call audio"] --> STT["Speech-to-Text<br/>faster-whisper (optional)"]
    end
    MIME --> EMAIL[("Email<br/>(pydantic domain model)")]
    STT -->|transcripts| EMAIL

    subgraph CORE["② Detection core"]
        PREP["EmailPreprocessor<br/>normalise · mask entities · 30 signals"]
        MODEL["Learned model<br/>TF-IDF word + char n-grams<br/>LogReg · LightGBM · NB · ensemble"]
        RULES["Rule engine<br/>18 explainable indicators"]
        DEC{"Decision<br/>FPR-budget thresholds<br/>+ rule escalation"}
        PREP --> MODEL --> DEC
        RULES --> DEC
    end
    EMAIL --> PREP
    EMAIL --> RULES

    subgraph CONTEXT["③ Semantic context"]
        IDX["Semantic index<br/>LSA (or multilingual SBERT)<br/>exact cosine kNN"]
        CAMP["Campaign discovery<br/>k-means + c-TF-IDF"]
    end
    EMAIL --> IDX

    DEC --> PRED["Prediction<br/>verdict · score · indicators<br/>attributions · neighbours"]
    IDX --> PRED
    PRED --> API["FastAPI /v1/*"]
    PRED --> CLI["Typer CLI"]
    API --> UI["Streamlit console"]
```

## Design principles

| Principle | How it shows up in the code |
|---|---|
| **Parse once, at the edge** | `ingestion/` turns every input into `domain.Email`. Nothing downstream knows about MIME, charsets or HTML. |
| **No train/serve skew** | Preprocessing is a scikit-learn transformer *inside* the pickled pipeline (`features/extractor.py`). Training and serving run the same code. The v0 prototype re-implemented features by hand at inference time and drifted (see [ADR-0002](adr/0002-single-pipeline-artifact.md)). |
| **Leakage-aware features** | Header features are excluded from the learned model because two corpora have no headers, so the model would learn *dataset identity*. Headers are handled by rules instead. |
| **Explainability by construction** | Every prediction carries (a) rule indicators with evidence, (b) exact log-odds attributions (linear coefficients / TreeSHAP), (c) nearest labelled neighbours. |
| **Defence in depth** | Rules can *escalate* a verdict (≥ 2 high-severity indicators → `suspicious`) but never downgrade the model. |
| **Operating points, not accuracy** | Thresholds are chosen on validation data from a *false-positive budget* (≤ 0.5 % quarantined, ≤ 3 % warned). |
| **Optional heavy dependencies** | STT (faster-whisper), multilingual embeddings (sentence-transformers), MLflow and Streamlit are extras. The core installs in seconds and runs on CPU. |
| **Integrity of artifacts** | Models are pickles, so they are verified by SHA-256 before loading, optionally against a digest pinned out-of-band ([ADR-0004](adr/0004-artifact-integrity.md)). |
| **12-factor runtime** | All runtime config comes from `PHISHGUARD_*` env vars (`settings.py`). Logs go to stderr, JSON in production. Probes and Prometheus metrics are built in. |

## Module map

```
src/phishguard/
├── domain.py              # Email, Prediction, Indicator, Verdict, Thresholds (the shared language)
├── ingestion/             # ① unstructured → structured
│   ├── mime.py            #   RFC 5322/MIME, mbox, attachments (never raises on bad mail)
│   ├── html.py            #   HTML → text, (href, text) link pairs, forms
│   └── urls.py            #   URL extraction incl. defanged URLs, host parsing
├── text/
│   ├── normalize.py       #   NFKC, entity masking, corpus-artefact removal
│   └── lexicons.py        #   EN/FR social-engineering lexicons (urgency, credentials, ...)
├── features/
│   ├── url.py             #   offline lexical URL analysis (IP, punycode, shorteners, ...)
│   └── extractor.py       #   EmailPreprocessor (sklearn transformer, 30 dense signals)
├── detection/indicators.py# rule engine: 18 indicators + rule verdict
├── models/
│   ├── specs.py           #   validated hyper-parameters
│   ├── pipelines.py       #   LogReg / LightGBM / ComplementNB / soft-voting ensemble
│   ├── explain.py         #   exact per-prediction attributions
│   └── detector.py        #   PhishingDetector + ModelCard + integrity checks
├── training/              # config (YAML) · splits · metrics · trainer · MLflow
├── semantic/              # ③ LSA / SBERT encoders · cosine index · campaign discovery
├── speech/                # STT protocol + faster-whisper adapter
├── service.py             # application façade used by API, CLI and UI
├── api/                   # FastAPI app factory, schemas, probes, metrics
├── cli.py                 # `phishguard` command
└── ui/streamlit_app.py    # analyst console (HTTP client of the API)
```

## Request lifecycle (`POST /v1/analyze/raw`)

```mermaid
sequenceDiagram
    autonumber
    participant GW as Mail gateway
    participant API as FastAPI
    participant SVC as AnalysisService
    participant ING as MIME parser
    participant STT as Transcriber
    participant DET as PhishingDetector
    participant IDX as SemanticIndex
    GW->>API: raw RFC 5322 bytes (+ X-API-Key)
    API->>SVC: analyze_raw(bytes)
    SVC->>ING: parse_email()
    ING-->>SVC: Email (text, links, attachments)
    opt audio attachment and STT enabled
        SVC->>STT: transcribe(payload)
        STT-->>SVC: transcript appended to Email
    end
    SVC->>DET: predict(email)
    DET->>DET: prepare → score → explain
    DET->>DET: rules → verdict = max(model, rules)
    SVC->>IDX: search(normalised text, k)
    IDX-->>SVC: neighbours + kNN score
    SVC-->>API: Prediction
    API-->>GW: 200 JSON (verdict, score, indicators, attributions, neighbours)
```

## Where this sits in a real mail-security stack

PhishGuard is **one layer**. It does not replace the others:

1. **SMTP / gateway**: SPF, DKIM, DMARC evaluation (PhishGuard *consumes* `Authentication-Results`).
2. **Reputation and enrichment**: domain age, URL/IP threat feeds, sandbox detonation of
   attachments and links. These are intentionally *not* in the model: they need network
   access and change hourly.
3. **Content analysis**: **← PhishGuard** (NLP model + rules + semantic context).
4. **Human loop**: `suspicious` verdicts go to a SOC analyst queue. Analyst labels feed
   back into training (see *Future work* in the report).

## Scaling notes

| Concern | Current | Path when it matters |
|---|---|---|
| Throughput | ~15 ms/email (p50, attributions included) on one CPU core (see model card). Stateless, so it scales horizontally via the HPA. | Batch endpoint; ONNX export of the linear model. |
| Semantic index size | Exact NumPy search, ~50k vectors in a few ms | FAISS/HNSW behind the same `SemanticIndex` interface beyond ~10⁶ vectors. |
| Model size | Dominated by TF-IDF vocabularies | Hashing vectoriser; vocabulary pruning. |
| Drift | Model card + reports per training run | Scheduled re-training on analyst-labelled data, champion/challenger via MLflow. |
