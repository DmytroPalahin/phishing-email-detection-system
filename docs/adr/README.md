# Architecture Decision Records

Short records of significant decisions, written in the
[Nygard format](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions):
context → decision → consequences. New ADRs are append-only. To change a decision, write
a new ADR that supersedes the old one.

| # | Decision | Status |
|---|---|---|
| [0001](0001-uv.md) | uv for environments, locking and packaging (replaces conda + setuptools) | Accepted |
| [0002](0002-single-pipeline-artifact.md) | One scikit-learn pipeline artifact, preprocessing included | Accepted |
| [0003](0003-model-families.md) | Linear + GBDT + NB ensemble on TF-IDF. TensorFlow/LSTM dropped | Accepted |
| [0004](0004-artifact-integrity.md) | SHA-256-verified joblib artifacts with optional out-of-band pin | Accepted |
| [0005](0005-evaluation-protocol.md) | Dedup → stratified split → FPR-budget thresholds → cross-corpus | Accepted |
| [0006](0006-no-kedro-yet.md) | Plain Python training pipeline instead of Kedro (for now) | Accepted |
