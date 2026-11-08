# Exercises

Small, self-contained tasks to understand PhishGuard by observing, breaking and extending it.
Do them on a git branch. Section numbers (§) refer to [`concepts.md`](concepts.md).

Prerequisites: `uv sync`, a trained model in `models/champion` (`uv run phishguard train`).
For experiments use `configs/quick.yaml` (~5 min): it writes to `models/quick/`, so the champion is never overwritten.

## Level 1: observe

1. **Trace one email end to end** (§1–§12).
   `uv run phishguard predict data/samples/phishing_paypal.eml --json > /tmp/p.json`, then open
   the `.eml` next to it. For every indicator in `/tmp/p.json`, find the line of the email that
   triggered it. Which header produced `REPLY_TO_MISMATCH`? Which HTML tag produced `LINK_TEXT_MISMATCH`?
2. **Read the model card** (§19): `jq '{thresholds, latency_ms, dataset: .dataset.fingerprint, sha: .artifact_sha256}' models/champion/model_card.json`.
   Which field would you pin in Kubernetes, and why?
3. **Read the leaderboard** (§14, §16): `reports/leaderboard.md`. LightGBM has the lowest FPR at
   the quarantine threshold, yet the ensemble is champion. What metric was the selection based
   on, and on which split?
4. **Watch the API** (§21). `uv run phishguard serve`, send the same email twice to
   `/v1/analyze` (curl in [`api.md`](api.md)), then open `/metrics` and find
   `phishguard_verdicts_total`. Compare `/health` and `/ready`: when would they disagree?
5. **Look at campaigns** (§11): `uv run phishguard campaigns`. Which cluster is advance-fee
   fraud? Why do several clusters mention `cnn`?

## Level 2: break things on purpose

1. **Tampered artifact** (§18). `cp -r models/champion /tmp/m`, append one byte:
   `printf x >> /tmp/m/model.joblib`, then
   `uv run python -c "from phishguard.models import PhishingDetector; PhishingDetector.load('/tmp/m')"`.
   Why must the hash be checked *before* `joblib.load`, not after?
2. **A real train/serve skew, live** (§8). `analyze_url("http://198.51.100.7/x").subdomain_depth`
   returns `2`: the IP address is split on dots like a domain. Fix it in
   `src/phishguard/features/url.py` (IP hosts have depth 0) and add a test. Then answer: can you
   ship this fix **without retraining**? (No: `url_max_subdomain_depth` is a model feature, so the
   served features would no longer match the trained ones.) Retrain with `quick.yaml` and compare.
3. **Move the false-positive budget** (§16). In a copy of `configs/quick.yaml`, set
   `thresholds.phishing_max_fpr` to `0.001`, then to `0.05`. Train both and compare recall and FPR
   in `reports/quick/leaderboard.md`. Explain the trade-off to a non-technical manager in two sentences.
4. **Rules escalate, never downgrade** (§9, §12). Copy `data/samples/legit_meeting.eml`, change the
   `Authentication-Results` line to `spf=fail; dmarc=fail` and add a link to `http://203.0.113.5/x`.
   The model verdict stays `legitimate`, the final verdict becomes `suspicious`. Why would letting
   rules *downgrade* a verdict be dangerous?
5. **Optional dependency missing** (§4). Without the `stt` extra, `uv run phishguard transcribe x.wav`
   fails with an install hint instead of a stack trace. Find where that message is built.

## Level 3: extend

1. **New rule: QR-code phishing ("quishing").** Flag emails with an image attachment and wording
   such as "scan the QR code". Write the rule in `detection/indicators.py`, add it to `RULES`, and
   add one positive and one negative test in `tests/unit/test_indicators.py`.
2. **New language.** Add German (or Ukrainian) phrases to the lexicons in `text/lexicons.py`, with
   tests. What happens to the *model* until you retrain? (Lexicon counts are model features.)
3. **New model family.** Add a calibrated linear SVM (`CalibratedClassifierCV(LinearSVC())`) to
   `build_model`, put it in the candidates of a quick config and compare it in the leaderboard.
4. **Multilingual semantic search** (§10). `uv sync --extra embeddings`, set
   `semantic.encoder: sbert` in a quick config, train, and compare
   `phishguard search "votre colis est en attente" --index models/quick/index` with the LSA result.
5. **Business email routing.** Sketch (or build) a multi-class version for an insurer: *claim,
   complaint, contract change, other*. What stays (ingestion, normalisation, semantic search),
   what changes (labels, metrics per class, confusion matrix, one threshold per class)?

## Level 4: platform

1. **Experiment tracking.** `uv sync --extra tracking`, set `tracking.mlflow: true` in a quick
   config, train twice with different `C` for logistic regression, then `uv run mlflow ui` and
   compare the runs.
2. **Release.** Move the `Unreleased` entries of `CHANGELOG.md` under `1.0.0`, merge, then
   `git tag v1.0.0 && git push --tags`. Watch the Release workflow publish the image to GHCR and
   pull it: `docker pull ghcr.io/dmytropalahin/phishguard:1.0.0`.
3. **Continuous training with Airflow.** In the Airflow learning project, write a DAG:
   `build_dataset` → `train_candidate` (`configs/quick.yaml`, its own output dir) →
   `evaluate_against_champion` (same test split) → `@task.branch` → `promote` (copy the artifact,
   print the new SHA-256 to pin) or `keep_champion`. Make each task idempotent, pass only paths
   through XCom, and trigger it from an Asset such as "new analyst labels".
4. **Kubernetes locally.** With `kind` or `minikube`: build the image, load it into the cluster,
   replace the S3 init container with a local volume (or MinIO), `kubectl apply -k deploy/k8s`,
   and watch the readiness probe go green.
