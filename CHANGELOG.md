# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `docs/concepts.md`: the whole project step by step (what it is, where it is in the code, how to
  see it), with interview-style questions and answers.
- `docs/exercises.md`: hands-on tasks to observe, break and extend the project, in four levels.

### Changed

- CI: the macOS test job runs on pushes to `main` and manual runs only (macOS minutes are billed
  10× on private repositories); pull requests run lint, Linux tests, build and Docker. Every job
  now has a `timeout-minutes` limit so a hung job cannot burn the Actions budget.
- CI/CD: bump all GitHub Actions to their current majors (Node 24 runtime): `checkout` v7,
  `upload-artifact` v7, `setup-buildx` v4, `build-push` v7, `setup-qemu` v4, `login` v4,
  `metadata` v6, `action-gh-release` v3. `setup-uv` is pinned to the immutable `v10.3.3`
  (floating major tags are no longer published from v8 on).
- Dependabot groups updates into one PR per ecosystem instead of one PR per dependency.

### Fixed

- API: `/v1/analyze/raw`, `/v1/analyze/eml` and `/v1/analyze/audio` are `async` endpoints but ran
  CPU-bound parsing, scoring and speech-to-text directly, freezing the event loop (a 1 s
  transcription stalled every other request for 1 s). That work now runs in the threadpool; a
  regression test measures the event-loop freeze with a heartbeat coroutine.
- `src/phishguard/models/` was excluded by an unanchored `models/` rule in `.gitignore`; root-level
  ignore patterns are now anchored with `/`.
- macOS CI: install the OpenMP runtime (`libomp`) that LightGBM needs; a missing runtime now raises a
  clear `ImportError` with the install command instead of an opaque `dlopen` error.
- `configs/quick.yaml` wrote its artifacts to `models/` and could overwrite the champion; it now
  writes to `models/quick/`. Its documented run time is corrected to ~5 min (measured).

## [1.0.0] - 2026-11-04

Complete rewrite of the notebook prototype into a production-grade system.

### Added

- **Ingestion** of unstructured email: RFC 5322/MIME (`.eml`), `.mbox`, raw bytes and JSON;
  HTML→text with `(href, text)` link extraction, attachments metadata, defanged URLs.
- **Text normalisation** with entity masking (URL, e-mail, money, phone, number) and
  removal of corpus tokenisation artefacts.
- **30 engineered signals** (text shape, HTML forms, link-text mismatch, 12 lexical URL
  features, bilingual EN/FR social-engineering lexicons).
- **Rule engine** with 18 explainable indicators (link mismatch, display-name spoofing,
  Reply-To mismatch, SPF/DKIM/DMARC failure, dangerous attachments, callback phishing,
  vishing scripts, ...) that can escalate but never downgrade a verdict.
- **Models**: word+char TF-IDF logistic regression, LightGBM, Complement NB and a soft-voting
  ensemble; exact per-prediction attributions (linear, TreeSHAP, NB log-ratios).
- **Training pipeline**: content-fingerprint deduplication, stratified split, FPR-budget
  thresholds, calibration metrics, per-corpus and **leave-one-source-out** evaluation,
  model card, Markdown leaderboard, optional MLflow tracking.
- **Semantic analysis**: LSA encoder (optional multilingual sentence-transformers), cosine
  semantic search, kNN second opinion, unsupervised campaign discovery (k-means + c-TF-IDF).
- **Speech-to-Text** (optional `stt` extra): faster-whisper transcription of voicemail
  attachments and call recordings, vishing indicators.
- **REST API** (FastAPI): analyse JSON / raw / `.eml` / audio, batch, semantic search,
  model card, `/health`, `/ready`, Prometheus `/metrics`, API key, size limits.
- **CLI** (`phishguard`): `data build|synthetic`, `train`, `demo`, `predict`, `search`,
  `campaigns`, `transcribe`, `serve`, `ui`.
- **Streamlit analyst console** (optional `ui` extra).
- SHA-256 **artifact integrity** checks with optional out-of-band pin.
- **Tooling**: uv + `uv.lock`, Ruff, basedpyright, pytest + Hypothesis (95 % coverage),
  pre-commit, Makefile.
- **CI/CD**: GitHub Actions (lint, type-check, test matrix, wheel build, Docker end-to-end
  smoke test), tag-driven release to GHCR with SBOM/provenance, Dependabot.
- **Deployment**: multi-stage non-root Dockerfile, Compose, Kubernetes/Kustomize manifests
  (S3 model init container, probes, HPA, PDB, NetworkPolicy).
- **Documentation**: architecture, data, modeling, API, semantic search, STT, deployment,
  ADRs, and a LaTeX technical report.

### Changed

- Migrated from conda + setuptools to **uv** (ADR-0001).
- Replaced the hand-written inference path with a single serialised pipeline (ADR-0002).

### Removed

- TensorFlow/Keras LSTM (ADR-0003), `setup.py`, `environment.yml`.

## [0.0.1] - 2024-05-24

### Added

- Notebook prototype: TF-IDF + LightGBM, Naive Bayes and LSTM on the public corpora.

[Unreleased]: https://github.com/DmytroPalahin/phishing-email-detection-system/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/DmytroPalahin/phishing-email-detection-system/releases/tag/v1.0.0
[0.0.1]: https://github.com/DmytroPalahin/phishing-email-detection-system/commit/3ebfafa
