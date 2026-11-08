<div align="center">

# 🛡️ PhishGuard

**Explainable phishing detection for email and voice: NLP, semantic search and speech-to-text, production-ready.**

[![CI](https://github.com/DmytroPalahin/phishing-email-detection-system/actions/workflows/ci.yml/badge.svg)](https://github.com/DmytroPalahin/phishing-email-detection-system/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Types: basedpyright](https://img.shields.io/badge/types-basedpyright-1f5fbf)](https://docs.basedpyright.com)
[![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)](#-engineering-quality)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](docs/api.md)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Quickstart](#-quickstart) · [Results](#-results) · [How it works](#-how-it-works) · [API](docs/api.md) · [Docs](#-documentation) · [Technical report (PDF)](docs/report/report.pdf)

</div>

---

PhishGuard turns **unstructured messages** (raw MIME emails, HTML, attachments, voicemails)
into a verdict, a calibrated score and **the reasons behind it**:

```text
$ phishguard predict data/samples/phishing_paypal.eml          # output condensed
╭──────────────────────────────── 🛡️ PhishGuard verdict ────────────────────────────────╮
│ PHISHING   score: 1.000   (suspicious > 0.149, phishing > 0.589)   semantic kNN: 1.00 │
│ model: phishguard-ensemble 1.0.0+202611041705 · model verdict: phishing               │
╰───────────────────────────────────────────────────────────────────────────────────────╯
 severity  indicator               evidence
 high      CREDENTIAL_REQUEST      verify your identity
 high      IP_ADDRESS_URL          http://198.51.100.7/paypal/login.php
 high      LINK_TEXT_MISMATCH      shows 'paypal.com' → links to '198.51.100.7'
 high      AUTHENTICATION_FAILURE  spf=fail; dmarc=fail
 medium    URGENT_LANGUAGE         urgent; within 24 hours
 medium    THREAT_LANGUAGE         account has been suspended; unusual activity
 medium    BRAND_IMPERSONATION     mentions paypal, sent from paypa1-support.top
 medium    REPLY_TO_MISMATCH       From: paypa1-support.top; Reply-To: protonmail.com
 medium    DISPLAY_NAME_SPOOF      display name: PayPal Security; sender: paypa1-support.top
 + top model features (log-odds attributions) + nearest labelled emails (semantic search):
   0.85  malicious  nazario  "Account Notification"
   0.84  malicious  enron    "paypal notification ( your account is su…"
```

## ✨ Highlights

| | |
| --- | --- |
| 📨 **Email processing** | Robust RFC 5322/MIME, `.mbox`, HTML→text, link `(href, text)` pairs, attachments, defanged URLs. It never crashes on malformed mail. |
| 🧠 **NLP classification** | Word + character TF-IDF with 30 engineered signals, logistic regression / LightGBM / Complement NB / soft-voting ensemble, **0.9997 ROC-AUC** |
| 🔍 **Explainability** | 18 rule-based indicators with evidence, plus **exact** per-prediction attributions (linear and TreeSHAP) |
| 🧭 **Semantic analysis and search** | Latent Semantic Analysis (or multilingual Sentence-BERT) index: similar known threats, a kNN second opinion, unsupervised **campaign discovery** |
| 🎙️ **Speech-to-Text** | faster-whisper transcribes voicemail attachments and calls (EN/FR). Bilingual vishing detection. |
| 🇫🇷🇬🇧 **Bilingual** | Social-engineering lexicons in English and French. Character n-grams handle morphology. |
| ⚖️ **Honest evaluation** | Deduplication, FPR-budget thresholds, calibration, per-corpus and **leave-one-corpus-out** results |
| 🚀 **Production-ready** | FastAPI, Prometheus metrics, probes, SHA-256-verified artifacts, non-root Docker, Kubernetes, CI/CD |
| ⚡ **Fast** | ~15 ms per email (p50) on one CPU core, explanations included. No GPU needed. |

## 📊 Results

Five public corpora, **75,808 emails** after deduplication. Held-out test split of 15,162 emails.
Thresholds are fitted on validation data from a **false-positive budget**: 0.5 % of
legitimate mail quarantined, 3 % shown with a warning banner.

| Model | ROC-AUC | PR-AUC | Recall @ quarantine | FPR @ quarantine | Recall @ warn | FPR @ warn | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Ensemble** 🏆 | **0.9997** | **0.9998** | **99.13 %** | 0.54 % | **99.85 %** | 2.72 % | **0.0057** |
| Logistic regression | 0.9996 | 0.9997 | 98.61 % | 0.48 % | 99.77 % | 2.52 % | 0.0066 |
| LightGBM | 0.9996 | 0.9997 | 98.45 % | 0.38 % | 99.79 % | 2.71 % | 0.0062 |
| Complement NB | 0.9982 | 0.9983 | 96.41 % | 0.71 % | 99.36 % | 3.16 % | 0.0198 |

<p align="center">
  <img src="docs/assets/fig_roc_pr.png" alt="ROC curve with log-scale FPR, and precision-recall curve, for the four models" width="92%">
</p>

**The honest part: cross-corpus generalisation.** Train on four corpora, test on the fifth:

| Held-out corpus | ROC-AUC | Recall @ quarantine | FPR @ quarantine |
| --- | --- | --- | --- |
| CEAS 2008 | 0.767 | 99.96 % | 91.6 % |
| Enron-Spam | 0.913 | 79.1 % | 15.0 % |
| Ling-Spam | 0.978 | 79.0 % | 2.0 % |
| Nazario (phishing only) | – | 36.7 % | – |
| Nigerian fraud (fraud only) | – | 93.3 % | – |

In-distribution scores above 0.999 do **not** transfer to an unseen mail source. Each corpus
has its own era, organisation and attacker population. Phishing (Nazario) is especially
hard to recognise from spam-dominated training data. This result is why PhishGuard is built
in layers: rules that do not depend on training data, a semantic second opinion that flags
novel campaigns, thresholds re-fitted per deployment, and retraining on analyst labels.
Details: [modeling](docs/modeling.md) · [report](docs/report/report.pdf) · [`reports/leaderboard.md`](reports/leaderboard.md).

## ⚡ Quickstart

Requires **[uv](https://docs.astral.sh/uv/)** (`curl -LsSf https://astral.sh/uv/install.sh | sh` or `brew install uv`),
plus `brew install libomp` on macOS (OpenMP runtime for LightGBM).

```bash
git clone https://github.com/DmytroPalahin/phishing-email-detection-system.git
cd phishing-email-detection-system
uv sync                       # exact, locked environment in seconds
uv run phishguard demo        # 60-second demo on synthetic data, no download needed
```

Train on the real corpora (download instructions in [`data/README.md`](data/README.md)):

```bash
uv run phishguard data build                   # dedupe + harmonise → Parquet
uv run phishguard train -c configs/train.yaml  # ≈ 15–20 min on a laptop CPU
uv run phishguard predict data/samples/phishing_paypal.eml
uv run phishguard search "your parcel is waiting, pay the delivery fee" -k 5
uv run phishguard campaigns
uv run phishguard serve                        # → http://127.0.0.1:8000/docs
```

<details>
<summary><b>REST API example</b></summary>

```bash
curl -s localhost:8000/v1/analyze -H 'content-type: application/json' -d '{
  "sender": "PayPal Security <security@paypa1-support.top>",
  "subject": "Urgent: verify your account",
  "body": "Your account will be suspended within 24 hours. Verify at http://198.51.100.7/login"
}' | jq '{verdict, score, indicators: [.indicators[].code]}'

# raw RFC 5322 straight from a mail gateway
curl -s localhost:8000/v1/analyze/raw -H 'content-type: message/rfc822' \
     --data-binary @data/samples/phishing_paypal.eml | jq .verdict
```

Endpoints: `/v1/analyze`, `/v1/analyze/batch`, `/v1/analyze/raw`, `/v1/analyze/eml`,
`/v1/analyze/audio`, `/v1/search`, `/v1/model`, `/health`, `/ready`, `/metrics`. See [docs/api.md](docs/api.md).
</details>

<details>
<summary><b>Voice phishing (Speech-to-Text)</b></summary>

```bash
uv sync --extra stt
say -o /tmp/vm.aiff "Hello, this is the fraud department of your bank. Please stay on the line and read me the verification code we just sent you."
uv run phishguard transcribe /tmp/vm.aiff
# 🎙️ Transcript (en, 11.8s) … → VOICE_SOCIAL_ENGINEERING: "stay on the line; verification code"
```

French works out of the box (`fr`, language probability 0.999): *"ne raccrochez pas … code de vérification"*.
See [docs/speech-to-text.md](docs/speech-to-text.md).
</details>

<details>
<summary><b>Docker / Kubernetes</b></summary>

```bash
docker compose up --build                  # API on :8000, ./models mounted read-only
docker compose --profile ui up --build     # + Streamlit analyst console on :8501
kubectl apply -k deploy/k8s                # probes, HPA, PDB, NetworkPolicy, S3 model init container
```

See [docs/deployment.md](docs/deployment.md).
</details>

## 🧩 How it works

```mermaid
flowchart LR
    IN["📨 .eml · mbox · raw · JSON<br/>🎙️ voicemail / call"] --> ING["Ingestion<br/>MIME · HTML · links · STT"]
    ING --> E[("Email")]
    E --> P["Preprocessor<br/>normalise · mask · 30 signals"] --> M["TF-IDF model<br/>LR · LightGBM · NB · ensemble"]
    E --> R["Rule engine<br/>18 indicators"]
    M --> D{"Decision<br/>FPR thresholds<br/>+ rule escalation"}
    R --> D
    E --> S["Semantic index<br/>LSA / SBERT · kNN"]
    D --> O["Prediction<br/>verdict · score · reasons · neighbours"]
    S --> O
```

1. **Ingestion.** Every input becomes one typed `Email`. HTML is converted to text; inline
   tags are joined so that `<b>P</b>ayPal` becomes `PayPal`.
2. **Normalisation.** Unicode NFKC, then entities are masked (`__url__`, `__money__`,
   `__phone__`, ...). Corpus tokenisation artefacts are removed, so the model cannot learn *which dataset* an email came from.
3. **Learned model.** Word 1–2-grams and character 3–5-grams (robust to `p@ypal`), plus
   dense signals: URL lexical risk, HTML forms, link-text mismatch, and bilingual
   urgency / credential / threat / lure lexicons.
4. **Rule engine.** It encodes techniques the public data cannot teach a model (header
   spoofing, SPF/DKIM/DMARC failures, dangerous attachments, callback phishing, vishing).
   It can escalate a verdict but never downgrades one.
5. **Decision.** `phishing` above the 0.5 %-FPR threshold, `suspicious` above the 3 %-FPR threshold, otherwise `legitimate`.
6. **Context.** The nearest labelled emails in semantic space, plus a similarity-weighted kNN score as an independent second opinion.

<details>
<summary><b>The 18 indicators</b></summary>

| Severity | Indicators |
| --- | --- |
| 🔴 high | `LINK_TEXT_MISMATCH`, `DISPLAY_NAME_SPOOF`, `AUTHENTICATION_FAILURE`, `IP_ADDRESS_URL`, `URL_WITH_AT_SYMBOL`, `PUNYCODE_DOMAIN`, `DANGEROUS_ATTACHMENT`, `VOICE_SOCIAL_ENGINEERING`, `CREDENTIAL_REQUEST` (with a link or form) |
| 🟠 medium | `URGENT_LANGUAGE`, `THREAT_LANGUAGE`, `FINANCIAL_LURE`, `BRAND_IMPERSONATION`, `REPLY_TO_MISMATCH`, `CALLBACK_PHISHING`, `SHORTENED_URL`, `NONSTANDARD_PORT` |
| 🔵 low | `SUSPICIOUS_TLD`, `ARCHIVE_ATTACHMENT` |

</details>

Unsupervised **campaign discovery** (k-means on LSA embeddings + class-based TF-IDF) recovers
recognisable families without labels: pharmacy spam, 419 bank-transfer fraud, pirated
software, replica watches, stock pump-and-dump, and the 2008 fake-CNN-alert campaign
(`phishguard campaigns`).

## 🗂️ Project structure

```
├── src/phishguard/
│   ├── ingestion/        # MIME / mbox / HTML / URL parsing (unstructured → Email)
│   ├── text/             # normalisation, EN/FR lexicons
│   ├── features/         # URL analysis, EmailPreprocessor (sklearn transformer)
│   ├── detection/        # rule engine (18 indicators)
│   ├── models/           # pipelines, attributions, PhishingDetector + model card
│   ├── training/         # config, splits, metrics, trainer, MLflow
│   ├── semantic/         # LSA / SBERT encoders, cosine index, campaign discovery
│   ├── speech/           # STT protocol + faster-whisper adapter
│   ├── api/              # FastAPI app (probes, metrics, auth)
│   ├── service.py        # façade shared by API, CLI and UI
│   ├── cli.py            # `phishguard` command
│   └── ui/               # Streamlit analyst console
├── tests/                # unit + integration (123 tests, Hypothesis property tests)
├── configs/              # train.yaml, quick.yaml
├── data/                 # raw/ and processed/ (git-ignored), samples/ (committed)
├── reports/              # leaderboard.md, metrics.json (committed, regenerated by training)
├── docs/                 # architecture, data, modeling, API, semantic search, STT, deployment, ADRs, report/
├── deploy/k8s/           # Kustomize manifests
├── scripts/make_figures.py
├── Dockerfile · compose.yaml · Makefile · pyproject.toml · uv.lock
└── .github/              # CI, release, Dependabot, issue/PR templates
```

## 🧪 Engineering quality

| | |
| --- | --- |
| Environment | **uv** with `uv.lock` (reproducible), PEP 621/735, `src/` layout, optional extras for heavy features |
| Code quality | **Ruff** (lint + format, including bandit security rules), **basedpyright** with 0 errors, Google docstrings |
| Tests | **123 tests**, **95 % branch coverage** (85 % gate), Hypothesis property tests, fakes for optional dependencies |
| CI | lint → type-check → tests (py3.11–3.13 on Linux; macOS on `main`) → wheel smoke test → **Docker end-to-end test**; every job has a timeout |
| CD | tag `vX.Y.Z` → multi-arch image to GHCR with SBOM + provenance → GitHub Release from the CHANGELOG |
| Security | SHA-256-verified model artifacts (pinned out of band), non-root read-only container, no network calls in feature extraction, API key, size limits |
| Ops | `/health`, `/ready`, Prometheus `/metrics`, JSON logs, request IDs, model card per artifact |

```bash
make check     # ruff + basedpyright + pytest with coverage gate (what CI runs)
make help      # all developer commands
```

## 📚 Documentation

| | |
| --- | --- |
| [Getting started](docs/getting-started.md) | install, demo, training, CLI, API, extras |
| [**Concepts, step by step**](docs/concepts.md) | every stage from raw email to Kubernetes: what, where in the code, how to see it, plus interview questions |
| [Exercises](docs/exercises.md) | observe, break and extend the project, level by level |
| [Architecture](docs/architecture.md) | design principles, module map, request lifecycle, scaling |
| [Data](docs/data.md) | corpora, cleaning, leakage and shortcut pitfalls |
| [Modeling](docs/modeling.md) | features, models, evaluation protocol, limitations |
| [Semantic search](docs/semantic-search.md) | LSA, SBERT, kNN, campaign discovery |
| [Speech-to-Text](docs/speech-to-text.md) | voicemail phishing, vishing, Whisper |
| [API](docs/api.md) | endpoints, schemas, status codes, metrics |
| [Deployment](docs/deployment.md) | Docker, Kubernetes, CI/CD, release, operations |
| [ADRs](docs/adr/README.md) | why uv, single artifact, model choice, integrity, evaluation, no Kedro yet |
| [**Technical report (PDF)**](docs/report/report.pdf) | the whole project from A to Z, with theory primers and a glossary |

## 🗺️ Roadmap

- [ ] Fine-tune a multilingual transformer (XLM-R / CamemBERT) and compare it cross-corpus
- [ ] Active learning from analyst decisions on `suspicious` mail; champion/challenger in MLflow
- [ ] LLM-assisted triage with retrieval-augmented explanations (RAG over neighbours and threat intel)
- [ ] Enrichment service (domain age, URL reputation, sandboxing) outside the low-latency path
- [ ] Voice: WER on in-domain call audio, diarisation, segment-level intent scoring
- [ ] ONNX export of the linear champion; signed model cards; Grafana drift dashboard

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), the
[Code of Conduct](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md). Changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## 📄 License and citation

Code: [Apache-2.0](LICENSE). Datasets keep their original licences. See [`data/README.md`](data/README.md).
If you use this project, please cite it ([CITATION.cff](CITATION.cff)) and the dataset compilers
(Al-Subaiey et al., 2024, [arXiv:2405.11619](https://arxiv.org/abs/2405.11619)).

<div align="center"><sub>Built by <a href="https://github.com/DmytroPalahin">Dmytro Palahin</a> · <a href="https://www.linkedin.com/in/dmytro-palahin/">LinkedIn</a></sub></div>
