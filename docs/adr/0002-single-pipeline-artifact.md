# ADR-0002: One scikit-learn pipeline artifact, preprocessing included

**Status:** Accepted · **Date:** 2026-11-04

## Context
In v0, training-time features were computed in a notebook, and inference re-implemented
them by hand (`predict.py`). The two paths had already diverged:
`pd.factorize(sender_domain)` gave a *different integer* to the same domain at training and
inference time, and the column order had to be patched manually. This is the classic
**training/serving skew** bug. It is silent and catastrophic.

## Decision
The deployable unit is **one** `sklearn.pipeline.Pipeline`:
`EmailPreprocessor` (stateless) → `ColumnTransformer` (learned vocabularies, scaler) → classifier.
It is serialised as a single `model.joblib` together with a `model_card.json`.
For efficiency, the trainer runs the stateless step once and fits all candidates on its
output. It then re-assembles the champion with the same preprocessing class.

## Consequences
* ✅ The code that computes features at serving time *is* the code used at training time.
* ✅ One artifact to version, checksum, deploy and roll back.
* ⚠️ Pickled pipelines are tied to library versions. The model card records them, and
  serving must use the same versions (they are pinned by `uv.lock`).
