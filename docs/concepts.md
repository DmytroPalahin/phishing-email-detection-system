# PhishGuard concepts, step by step

The project follows one email from the moment it arrives to the moment a verdict leaves the API,
then covers how the model behind that verdict is trained, evaluated and shipped.

Each section: **what it is → where it is in this repo → how to see it yourself.**
Interview-style questions with short answers are collected at the end.
Hands-on tasks are in [`exercises.md`](exercises.md).

```
raw email / audio
  │  ① ingestion: MIME, HTML, URLs, speech-to-text          (§1–§4)
  ▼
Email (typed object)
  │  ② text normalisation + features                       (§5–§7)
  ├──────────────► ③ model: probability + attributions    (§8, §15)
  ├──────────────► ④ rules: indicators with evidence      (§9)
  ├──────────────► ⑤ semantic search: similar emails      (§10–§11)
  ▼
⑥ decision: thresholds + rule escalation → Prediction      (§12)
  │
  ▼  ⑦ served by FastAPI / CLI / Streamlit                   (§20–§22)

Offline: data (§13) → training and evaluation (§14–§17) → artifact (§18–§19) → CI/CD, Docker, K8s (§23–§26)
```

Commands below assume `uv sync` was run and a model exists in `models/` (`phishguard train`, or
`phishguard demo --output-dir models/demo` for a synthetic one).

---

## Part A. One email, from bytes to verdict

### 1. Email is unstructured data (RFC 5322 / MIME)

- An email is text: **headers** (`From`, `Reply-To`, `Subject`, `Authentication-Results`, …),
  then a **body**. MIME turns the body into a **tree of parts**: `multipart/alternative` holds a
  plain-text and an HTML version, `multipart/mixed` adds attachments. Each part has its own
  charset and transfer encoding (base64, quoted-printable).
- Real mail is broken: wrong charsets, malformed headers, HTML-only bodies. **The parser never
  raises**: it falls back to a lenient decode and keeps whatever it can.
- The output is one typed object, `Email`. Nothing downstream knows about MIME. This is the
  *parse once, at the edge* principle.

Where: `src/phishguard/ingestion/mime.py`: `parse_email`, `parse_eml`, `iter_mbox`. The fallbacks
are in `_text` (charset) and `_header` (malformed headers). `Email` is defined in `src/phishguard/domain.py`.

See it:

```bash
uv run python -c "
from phishguard.ingestion import parse_eml
e = parse_eml('data/samples/phishing_paypal.eml')
print(e.sender_domain, e.reply_to_domain, e.auth_results)
print(e.links)"
```

### 2. HTML: readable text and deceptive links

- `parse_html` returns **(text, links)**. `<script>` and `<style>` are dropped. Block tags end a
  line, and inline tags are joined *without* a separator, so `<b>P</b>ayPal` becomes `PayPal`
  (an obfuscation trick).
- Each link is kept as **(href, visible text)**. That pair powers the strongest phishing signal:
  the text shows `https://www.paypal.com` while the link goes to `http://198.51.100.7/…`
  (`LINK_TEXT_MISMATCH`).

Where: `src/phishguard/ingestion/html.py` (`parse_html`, `count_forms`),
`src/phishguard/features/extractor.py` (`count_link_mismatches`).

### 3. URLs: extraction, defanging, lexical risk

- `extract_urls` finds `http(s)://…`, bare `www.…` and **defanged** URLs used in security
  reports (`hxxp://evil[.]com`), then refangs and de-duplicates them.
- `analyze_url` computes risk properties **without any network call**: raw IP host, URL
  shortener, punycode / non-ASCII host (homograph attacks), `@` in the authority
  (`http://paypal.com@evil.io`), subdomain depth, abused TLD, non-standard port, credential
  keywords in the path.
- No DNS, no HTTP fetch: inference stays fast and deterministic, and **we never contact the
  attacker's server**. Reputation lookups belong in a separate enrichment service.

Where: `src/phishguard/ingestion/urls.py` (`extract_urls`, `refang`, `url_host`, `same_site`),
`src/phishguard/features/url.py` (`analyze_url`, `aggregate_url_features`, `URL_FEATURES`).

See it:

```bash
uv run python -c "
from phishguard.ingestion import extract_urls
from phishguard.features import analyze_url
print(extract_urls('see hxxps://evil[.]com/login and www.bit.ly/x'))
print(analyze_url('http://paypal.com@198.51.100.7:8080/login'))"
```

### 4. Speech-to-Text: voicemail phishing and vishing

- Two voice cases: a **voicemail attached to an email** ("You have a new voice message") and a
  **phone call recording**. Both are transcribed, and the transcript goes into
  `Email.transcripts`, so the rest of the pipeline is unchanged.
- Backend: **faster-whisper** (Whisper on CTranslate2, int8 on CPU). It uses voice-activity
  detection (VAD) to skip silence and detects the language itself (EN/FR tested).
- Audio is decoded by our own `decode_audio` (PyAV → 16 kHz mono float32), because
  faster-whisper 1.2's bundled decoder passes an argument that PyAV ≥ 15 removed.
- Pluggable: anything with `transcribe(audio) -> Transcript` works (`Transcriber` protocol),
  for example a cloud STT or transcripts from a callbot platform.

Where: `src/phishguard/speech/transcriber.py` (`Transcriber`, `Transcript`,
`transcribe_attachments`), `src/phishguard/speech/whisper.py` (`FasterWhisperTranscriber`,
`decode_audio`). Optional extra: `uv sync --extra stt`.

See it (macOS):

```bash
say -o /tmp/vm.aiff "This is your bank. Please stay on the line and read me the verification code."
uv run phishguard transcribe /tmp/vm.aiff
```

### 5. Text normalisation

```
"URGENT: pay $1,000 at http://evil.io now!"  →  "urgent pay __money__ at __url__ now"
```

- Unicode **NFKC** folds look-alike characters. Text is lower-cased.
- **Entity masking**: URLs, e-mail addresses, amounts, phone numbers and numbers become tokens
  (`__url__`, `__email__`, `__money__`, `__phone__`, `__num__`). The model learns "contains a
  link", not one URL that will never repeat.
- **Corpus artefacts** are removed. Enron and Ling-Spam were tokenised by their authors
  (`"hello , world ."`). Without this step the model can learn *which dataset* an email came
  from instead of *whether it is malicious* (§13).

Where: `src/phishguard/text/normalize.py` (`normalize_text`).

### 6. Social-engineering lexicons (EN + FR)

- Phishing works by persuasion: **urgency, authority, fear, greed** (Cialdini). Six phrase lists
  encode them: `URGENCY`, `CREDENTIALS`, `FINANCIAL`, `THREAT`, `VISHING`, `BRANDS`.
- Matching is accent-insensitive (`immédiatement` = `immediatement`), with word boundaries
  (`insurgent` does not match `urgent`).
- Two consumers: the model (as counts, §7) and the rule engine (as evidence, §9).

Where: `src/phishguard/text/lexicons.py` (`Lexicon.find`, `Lexicon.count`).

### 7. Features: sparse TF-IDF + 30 dense signals

- **TF-IDF** weights a term by how often it appears in the email and how rare it is across
  emails: `(1 + log tf) · (log((1+N)/(1+df)) + 1)`, then each email vector is L2-normalised.
  - **word 1–2-grams**: phrases such as `verify your`, `account suspended`;
  - **character 3–5-grams** (`char_wb`): robust to `p@ypal`, typos and French inflections.
    Only the first 3,000 characters are used for them (`char_window`), which bounds the cost.
- **30 dense signals**: text shape (length, uppercase ratio, `!` count, `Re:` subject, …),
  HTML (has HTML, `<form>` count, link-text mismatch), 12 URL features (§3), 6 lexicon counts (§6).
- **Leakage-aware selection**: header features are *not* given to the model. Two corpora have no
  headers, so "has a sender" would mean "comes from Nazario/CEAS". Headers go to the rules.

Where: `src/phishguard/features/extractor.py` (`EmailPreprocessor`, `prepare_row`,
`NUMERIC_FEATURES`). The TF-IDF settings are in `src/phishguard/models/pipelines.py`.

See it:

```bash
uv run python -c "
from phishguard.domain import Email
from phishguard.features import EmailPreprocessor, emails_to_frame
row = EmailPreprocessor().transform(emails_to_frame([Email(subject='Hi', body='Verify at http://bit.ly/x NOW!!!')]))
print(row.T.head(20))"
```

### 8. Models and the single-pipeline artifact

Every model is the same scikit-learn shape:

```
Pipeline([("prepare", EmailPreprocessor()),                      # stateless
          ("model",   Pipeline([("features", ColumnTransformer),  # learned: vocabularies, scaler
                                ("clf", <classifier>)]))])
```

| Candidate | Input | Why it is here |
| --- | --- | --- |
| Logistic regression | word + char TF-IDF + scaled signals (~500k columns) | strong linear baseline, exact explanations |
| LightGBM | word TF-IDF (30k) + raw signals | non-linear interactions between signals |
| Complement Naive Bayes | word TF-IDF | the classic spam filter, very fast |
| Soft-voting ensemble (0.5 / 0.4 / 0.1) | the three above | **champion**: best recall at the quarantine threshold |

- **Train/serve skew** is the bug where features are computed differently in training and in
  production. The v0 prototype had it: `pd.factorize` mapped the same sender domain to different
  integers in the notebook and in `predict.py`. Fix: preprocessing lives *inside* the pickled
  pipeline, so one code path serves both (ADR-0002).
- The trainer runs the expensive stateless step **once**, fits all candidates on its output, then
  re-assembles the champion with `assemble()`. `PrefitSoftVoting` averages already-fitted members
  instead of refitting them like `VotingClassifier` would.

Where: `src/phishguard/models/pipelines.py` (`build_logreg`, `build_lightgbm`,
`build_naive_bayes`, `assemble`, `PrefitSoftVoting`), `src/phishguard/models/specs.py` (hyper-parameters).

### 9. Rule engine: explainable indicators, defence in depth

- 18 rules, each encoding one phishing technique, each returning an `Indicator(code, severity,
  description, evidence)`. Examples: `LINK_TEXT_MISMATCH`, `DISPLAY_NAME_SPOOF`,
  `AUTHENTICATION_FAILURE` (SPF/DKIM/DMARC), `DANGEROUS_ATTACHMENT` (`.exe`, `.iso`, `.html`, macros),
  `CALLBACK_PHISHING` (phone number + invoice context), `VOICE_SOCIAL_ENGINEERING`.
- Why rules if we have a model? (1) they cover signals the public data cannot teach (headers,
  authentication, attachments); (2) they give **human-readable reasons**; (3) they do not depend
  on training data, so they keep working when the model meets a new mail stream (§17).
- **Escalate, never downgrade**: two or more HIGH indicators raise a `legitimate` model verdict
  to `suspicious`. Rules alone never quarantine.

Where: `src/phishguard/detection/indicators.py` (`RULES`, `detect_indicators`, `rule_verdict`).
The combination happens in `PhishingDetector._decide` (`src/phishguard/models/detector.py`).

See it: `uv run phishguard predict data/samples/phishing_paypal.eml` (9 indicators) and
`data/samples/callback_invoice_fr.eml` (French callback scam).

### 10. Semantic analysis: LSA embeddings and similarity search

- Lexical models match **words**. Semantic models match **meaning**.
- **LSA** (Latent Semantic Analysis) = TF-IDF matrix → truncated **SVD** to 256 dimensions →
  L2-normalise. Terms that co-occur (`password`, `verify`, `login`) end up on the same latent
  dimensions, so emails can be close without sharing words. Offline, CPU, deterministic.
- **Cosine similarity**: for unit vectors it is a dot product. Searching the whole index is one
  matrix-vector product (exact search, a few ms for ~53k emails).
- The index is built from the **training split only**, so a test email is never its own neighbour.
- Optional multilingual **Sentence-BERT** encoder (`uv sync --extra embeddings`) for
  cross-lingual matching (a French email near its English template).

Where: `src/phishguard/semantic/encoders.py` (`LsaEncoder`, `TextEncoder` protocol),
`src/phishguard/semantic/index.py` (`SemanticIndex.build/search/save/load`),
`src/phishguard/semantic/sbert.py`.

See it: `uv run phishguard search "votre colis est en attente, payez les frais" -k 3`.

### 11. kNN second opinion and campaign discovery

- **kNN score** = similarity-weighted share of malicious neighbours. It is independent of the
  classifier. When the two disagree strongly, the email is *novel* and worth an analyst's look.
- **Campaign discovery**: attackers reuse templates, so a campaign is a dense region in semantic
  space. MiniBatch **k-means** (k = 12) clusters the malicious training emails, and **c-TF-IDF**
  (class-based TF-IDF, as in BERTopic) names each cluster: the terms whose weight inside the
  cluster most exceeds the corpus average. It finds pharmacy spam, 419 bank-transfer fraud,
  replica watches, stock pump-and-dump and the 2008 fake-CNN-alert campaign, without labels.

Where: `SemanticIndex.knn_score`, `src/phishguard/semantic/campaigns.py` (`discover_campaigns`).
See it: `uv run phishguard campaigns`.

### 12. The decision: thresholds and the three-way verdict

| Verdict | Rule | Mail-flow action |
| --- | --- | --- |
| `phishing` | score > quarantine threshold (0.589) | quarantine |
| `suspicious` | score > warning threshold (0.149), or ≥ 2 HIGH indicators | deliver with a warning banner / analyst queue |
| `legitimate` | otherwise | deliver |

The thresholds are **not** 0.5. They are chosen from false-positive budgets (§16) and stored in
the model card. The comparison is strict (`>`), see §16 for why.

Where: `Thresholds.verdict` in `src/phishguard/domain.py`, `PhishingDetector._decide`.

---

## Part B. How the model is built

### 13. Data: five corpora, duplicates and shortcuts

- Five public corpora from one Kaggle dataset: CEAS 2008, Enron-Spam, Ling-Spam, Nazario
  (phishing only), Nigerian fraud (fraud only). **76,677** emails raw → **75,808** after cleaning.
- **Label semantics differ**: `1` is spam in three corpora and phishing/fraud in two. So the task
  is framed as *malicious vs. legitimate*.
- Cleaning (`phishguard data build`, Polars): harmonise columns → fingerprint the *normalised*
  content (`content_key`) → drop fingerprints with **conflicting labels** (0 found) → drop
  **duplicates** (869 found). Duplicates on both sides of a split turn evaluation into a memory test.
- **Shortcut learning**: when a feature reveals the source corpus, it reveals the label for free.
  Mitigated by §5 (artefact removal), §7 (no header features in the model) and measured by §17.

Where: `src/phishguard/datasets/corpora.py` (`CORPORA`, `build_dataset`, `content_key`).
Docs: [`data.md`](data.md).

### 14. Splits and the training protocol

- **70 / 10 / 20** train / validation / test, **stratified on source × label**, so every corpus
  appears in every split.
- **Validation** is used for everything that is *chosen*: thresholds, model selection.
  **Test** is touched once per candidate, only to report numbers. Choosing on test leaks it.
- Selection metric: **recall at the quarantine threshold**, i.e. how many attacks are caught at a
  fixed cost to legitimate mail.
- The whole run is described by one validated YAML file (`TrainConfig`), so it is reproducible.

Where: `src/phishguard/training/splits.py` (`stratified_split`, `leave_one_source_out`),
`src/phishguard/training/trainer.py` (`train`, `_evaluate`), `configs/train.yaml`, `configs/quick.yaml`.

### 15. Explainability: exact per-prediction attributions

- **Logistic regression**: log-odds = Σ wᵢxᵢ + b, so each feature's contribution is exactly `wᵢxᵢ`.
- **LightGBM**: exact **TreeSHAP** values via LightGBM's own `pred_contrib=True` (no `shap` dependency).
- **Complement NB**: `xᵢ · (log P(wordᵢ | malicious) − log P(wordᵢ | legitimate))`.
- **Ensemble**: the attributions of its highest-weighted member.
- Dense signals are standardised, so their attributions are relative to the *average* training
  email: a negative weight on a feature with value 0 means "less of this than usual".
- Performance story: building the names of ~466k features on every request made explanations
  ~60× slower than scoring (536 ms p50). Caching them per fitted model brought end-to-end
  latency to ~15 ms.

Where: `src/phishguard/models/explain.py` (`explain_prepared`, `feature_names`, `pretty_name`).

### 16. Metrics and thresholds from a false-positive budget

| Metric | Question it answers |
| --- | --- |
| Precision | of the emails we flagged, how many were malicious? |
| Recall (TPR) | of the malicious emails, how many did we flag? |
| FPR | of the legitimate emails, how many did we wrongly flag? |
| ROC-AUC | probability that a random malicious email scores above a random legitimate one |
| PR-AUC (average precision) | ranking quality when positives matter most |
| Brier score, ECE | is a score of 0.8 really "80 % chance"? (calibration) |

- **Accuracy is misleading**: with 1 phishing email in 1,000, "never flag" is 99.9 % accurate.
- Security teams reason in **recall at a fixed false-positive budget**: at most **0.5 %** of
  legitimate mail quarantined, at most **3 %** warned. `threshold_at_fpr` takes the validation
  scores of legitimate emails and returns the score that only the allowed number of them exceed.
- The rule is **`score > threshold`**. A Hypothesis property test found that with `>=` the budget
  is violated when many scores are exactly 1.0.

Where: `src/phishguard/training/metrics.py` (`threshold_at_fpr`, `select_thresholds`,
`operating_point`, `expected_calibration_error`, `evaluate_scores`).

See it: `reports/leaderboard.md`, and `docs/report/report.pdf` §8 for the curves.

### 17. Results, and the honest part: cross-corpus generalisation

- Test split (15,162 emails): the ensemble reaches **ROC-AUC 0.9997** and catches **99.13 %** of
  malicious emails at **0.54 %** FPR (precision 99.5 %, ECE 0.009).
- **Leave-one-corpus-out**: train on four corpora, test on the fifth. CEAS held out: ROC-AUC
  0.77, and at the learned threshold 91.6 % of its legitimate mail is flagged. Nazario held out:
  only 36.7 % of its phishing is caught.
- Meaning: in-distribution numbers do **not** transfer to a new mail source (other era,
  organisation, attacker population). This motivates the layered design: rules, kNN second
  opinion, thresholds re-fitted per deployment, retraining on analyst labels.

Where: `run_cross_corpus` in `src/phishguard/training/trainer.py`, `reports/leaderboard.md`.

---

## Part C. Shipping and operating it

### 18. Artifacts and integrity

- One artifact directory: `model.joblib` (the full pipeline) + `model_card.json`.
- **Pickle executes code when loaded.** `PhishingDetector.load` hashes the file with SHA-256
  **before** unpickling and refuses on mismatch. In production the expected digest is also
  pinned out of band (`PHISHGUARD_MODEL_SHA256` in the Kubernetes ConfigMap), so replacing both
  files is not enough. The semantic index does the same for its encoder (ADR-0004).
- `load()` runs one warm-up prediction so caches exist before the first real request.

Where: `src/phishguard/models/detector.py` (`PhishingDetector.save/load/warmup`, `sha256_file`,
`ArtifactIntegrityError`).

### 19. Model card and reproducibility

The model card records what operations need: model type and version, **thresholds**, test and
validation metrics, latency (p50/p95/p99), the dataset **fingerprint** (hash of all email ids),
the full training config, library versions, the artifact SHA-256, intended use and limitations.

Where: `ModelCard` and `runtime_environment` in `src/phishguard/models/detector.py`.
See it: `cat models/champion/model_card.json`, or `GET /v1/model`.

### 20. The service layer

`AnalysisService` is the one entry point shared by the API, the CLI and the UI. It composes
ingestion → (STT) → detector → (semantic search). Optional parts degrade gracefully: no index
means no neighbours, no STT means `/v1/analyze/audio` answers 501, and the rest still works.

Where: `src/phishguard/service.py` (`AnalysisService.from_settings`, `analyze`, `analyze_raw`,
`analyze_audio`, `search`).

### 21. REST API (FastAPI)

- App factory `create_app()`. The `lifespan` hook loads the model once at startup. If there is no
  model yet, the app still starts and `/ready` answers 503.
- Endpoints: `/v1/analyze` (JSON), `/v1/analyze/batch` (≤ 100), `/v1/analyze/raw` (RFC 5322 body),
  `/v1/analyze/eml` (upload), `/v1/analyze/audio`, `/v1/search`, `/v1/model`.
- Kubernetes-style probes: `/health` (liveness: the process is up) vs `/ready` (readiness: a model
  is loaded and traffic can come).
- Security: optional `X-API-Key` compared with `secrets.compare_digest` (constant time); size limit
  (413) checked on `Content-Length` **and** on the body itself (chunked uploads have no length).
- Observability: `/metrics` for Prometheus (requests, latency histogram, verdicts per channel),
  `x-request-id` and `x-process-time-ms` headers, JSON logs.
- **Sync vs async endpoints**: FastAPI runs plain `def` endpoints in a threadpool, but `async def`
  endpoints run *on* the event loop. Those that must `await` the upload (`/raw`, `/eml`, `/audio`)
  therefore hand the CPU-bound work to `run_in_threadpool`; otherwise a 1 s transcription would
  freeze every other request for 1 s. `test_cpu_bound_work_does_not_block_the_event_loop` measures it.
- Gotcha met while building it: with `from __future__ import annotations`, a dependency alias
  defined *inside* the factory cannot be resolved by FastAPI. It must live at module level.

Where: `src/phishguard/api/app.py`, `src/phishguard/api/schemas.py`. Docs: [`api.md`](api.md).
See it: `uv run phishguard serve`, then open http://127.0.0.1:8000/docs.

### 22. Configuration

| What | How | Where |
| --- | --- | --- |
| Training run | one YAML file, validated by pydantic (wrong key or value → clear error) | `configs/*.yaml`, `training/config.py` |
| Service at runtime | environment variables `PHISHGUARD_*` (12-factor) | `settings.py` (`PHISHGUARD_MODEL_DIR`, `PHISHGUARD_API_KEY`, `PHISHGUARD_STT_ENABLED`, …) |
| Hyper-parameters | typed specs with defaults | `models/specs.py` |

### 23. Environment and code quality

- **uv**: one tool for Python versions, virtualenvs and packages. `pyproject.toml` declares,
  `uv.lock` pins the full dependency graph for every platform, so local, CI and Docker get
  identical versions (ADR-0001).
- **Dependency groups** (`dev`, `report`) are for tooling. **Extras** (`stt`, `embeddings`,
  `tracking`, `ui`) are optional runtime features, so the core install has no PyTorch.
- **Ruff** (lint + format, including bandit security rules), **basedpyright** (type checking),
  **pre-commit** hooks, `make check` = what CI runs.

### 24. Testing strategy

- **124 tests, 95 % branch coverage** (CI fails below 85 %).
- **Unit**: parsers (bad charsets, nested MIME, mbox), URL analysis, lexicons, **every rule with a
  positive and a negative case**, metrics, splits.
- **Property-based (Hypothesis)**: generated inputs check invariants, for example "URL
  extraction never raises" and "the threshold never exceeds the FPR budget".
- **Integration**: a session fixture trains all four model families on 400 synthetic emails, then
  tests the artifact (save, load, tamper detection), every API endpoint and the CLI.
- **Fakes for heavy dependencies**: Whisper, sentence-transformers and MLflow are replaced by
  objects injected into `sys.modules`. CI needs no GPU and downloads no model.

Where: `tests/unit/`, `tests/integration/`, `tests/conftest.py`, `tests/helpers.py`.
See it: `make test`, `make cov`.

### 25. CI/CD (GitHub Actions)

- `ci.yml`, on every PR and push to `main`: lint + types → tests (Python 3.11–3.13 on Linux;
  3.13 on macOS only for pushes to `main`, because macOS minutes cost 10× on private repos) →
  wheel build and smoke test → **Docker end-to-end test** (build the image, train a demo model
  inside it, serve it, call `/v1/analyze`). Every job has a `timeout-minutes` limit.
- `release.yml`, on a `vX.Y.Z` tag: check the tag matches `pyproject.toml`, build a multi-arch image
  (amd64/arm64) with SBOM and provenance, push it to GHCR, create a GitHub Release from the CHANGELOG.
- Dependabot: one grouped PR per ecosystem per week.
- Bugs this pipeline caught: an unanchored `models/` rule in `.gitignore` that excluded the
  `src/phishguard/models/` package (green locally, red on a clean clone), and LightGBM needing
  `libomp` on the macOS runner.

### 26. Docker and Kubernetes

- **Docker**: multi-stage build with uv (dependencies cached in their own layer), slim runtime,
  non-root user, read-only root filesystem, `HEALTHCHECK`. The image holds **code only**; models are
  mounted at `/models`, so code and model are released independently.
- **Kubernetes** (`deploy/k8s/`, Kustomize): an init container syncs the model from **S3** into an
  `emptyDir`; probes on `/health` and `/ready`; **HPA** (2 → 10 pods on CPU); **PDB**;
  **NetworkPolicy**; `securityContext` that passes the *restricted* Pod Security profile; SHA-256
  pinned in the ConfigMap.

See it: `docker compose up --build`, `kubectl kustomize deploy/k8s`.

### 27. Operating the model

| Signal | Where | Meaning |
| --- | --- | --- |
| Verdict mix changes (`phishguard_verdicts_total`) | Prometheus | new campaign, or broken upstream parsing |
| kNN score and model score disagree often | logs / API | novel campaign, sample emails for labelling |
| p95 latency rises (`phishguard_request_seconds`) | Prometheus | oversized emails, scale out |
| new labelled data | analyst queue | retrain, compare with the champion on the same test split, promote via the model card |

---

## Interview questions (answer them using this project)

1. **Walk me through your project in two minutes.**
   Unstructured email in (MIME/HTML/voicemail) → typed `Email` → TF-IDF + 30 signals → ensemble
   score + 18 rules + semantic neighbours → three-way verdict with reasons. Trained on 75,808
   deduplicated emails, ROC-AUC 0.9997, 99.1 % recall at 0.5 % FPR, ~15 ms per email, shipped as
   FastAPI + Docker + K8s with CI/CD. Biggest learning: cross-corpus performance drops sharply (§17).
2. **Why not BERT?** The linear TF-IDF model is already at 0.9997 in-distribution, trains in about
   two minutes on CPU, explains itself exactly and serves in milliseconds. Where a transformer
   could help is cross-corpus generalisation, which is the next experiment. Adopt it only if it wins *there*.
3. **How do you handle class imbalance and false positives?** `class_weight="balanced"`;
   thresholds from an FPR budget on legitimate mail (independent of the base rate); three-way
   decision with human review for `suspicious` (§12, §16).
4. **Why not accuracy? Which metrics do you use?** §16.
5. **What is data leakage? Where could it happen here?** Duplicates across splits, corpus identity
   shortcuts, choosing thresholds or models on the test set. Fixes: §13, §14.
6. **What is train/serve skew and how did you avoid it?** §8.
7. **How do you explain a prediction?** Rules with evidence (§9), exact attributions (§15),
   nearest labelled neighbours (§10).
8. **How would the model behave on our company's emails?** Honestly: worse than 0.9997. §17
   shows a sharp drop on unseen corpora. Plan: re-fit thresholds on local validation data, run
   in shadow mode, label disagreements, retrain.
9. **What is semantic search, and how does LSA work?** §10. When would you move to SBERT and a
   vector database (FAISS, pgvector)? Cross-lingual needs, or more than ~10⁶ vectors.
10. **How would you evaluate speech-to-text?** Word error rate on in-domain audio (8 kHz telephone,
    noise), then the downstream task metric (intent/vishing detection): match predicted call
    reasons to human-validated ground truth and build a confusion matrix.
11. **How do you deploy and monitor a model?** §18–§27.
12. **How do you make a pickled model safe to load?** §18.
13. **How do you test ML code?** §24: unit, property-based, integration on synthetic data, fakes.
14. **How would you retrain this regularly?** An Airflow DAG: collect analyst labels → build dataset
    → train → evaluate against the champion on a fixed test set → promote only if better (assets or
    a sensor on new labels). See exercise 4.3.
15. **GDPR?** Emails are personal data: score inside the perimeter, log verdicts not content,
    define retention for analyst samples, never commit real emails (only hand-written samples here).
16. **What would you do with an LLM here?** Not as the first-line classifier (cost, latency, prompt
    injection *from the email itself*). Good uses: analyst-facing explanations grounded in the
    retrieved neighbours (RAG), triage of ambiguous `suspicious` cases.
17. **How would you turn this into business email routing for an insurer?** Keep ingestion,
    normalisation, rules and semantic search; change the labels (claim, complaint, contract
    change, …) to a multi-class model; evaluate per class with a confusion matrix.
18. **Tell me about a bug you found.** Pick one: the 536 ms → 15 ms latency fix (§15), the
    Hypothesis threshold bug (§16), the `.gitignore` package exclusion caught by CI (§25), or the
    PyAV incompatibility in STT (§4).
