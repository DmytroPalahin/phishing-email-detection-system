# ADR-0004: SHA-256-verified joblib artifacts with an optional out-of-band pin

**Status:** Accepted · **Date:** 2026-11-04

## Context
joblib/pickle deserialisation executes arbitrary code. A swapped model file amounts to
remote code execution in the API. Safer formats (ONNX, skops) do not cover the whole
pipeline (custom transformer, LightGBM, sparse ColumnTransformer) without significant extra work.

## Decision
* `PhishingDetector.save` records the SHA-256 of `model.joblib` in `model_card.json`.
* `PhishingDetector.load` hashes the file **before** unpickling it and refuses on mismatch.
* Production pins the expected digest **out of band** (`PHISHGUARD_MODEL_SHA256` in the
  Kubernetes ConfigMap). An attacker who can replace both files still cannot pass the pin.
* The semantic index applies the same check to its pickled encoder.

## Consequences
* ✅ Corruption and tampering are detected before any code runs.
* ⚠️ The pin must be updated with every model release (it is printed in the model card).
* Future: sign model cards (Sigstore/cosign) and export the linear champion to ONNX.
