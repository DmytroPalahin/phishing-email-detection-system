# ADR-0005: Evaluation protocol

**Status:** Accepted · **Date:** 2026-11-04

## Context
v0 reported accuracy on a random split of concatenated corpora, with no deduplication and
thresholds fixed at 0.5. That overestimates real performance in three ways: duplicates
leak, corpus identity is a shortcut, and 0.5 is not an operating point anyone would choose.

## Decision
1. Content-fingerprint **deduplication** (and label-conflict removal) before splitting.
2. **Stratified** 70/10/20 split on `source × label`.
3. Candidate selection and threshold fitting on **validation only**. Test is used once.
4. Thresholds from **FPR budgets** on legitimate mail: 0.5 % (quarantine), 3 % (warn).
   The rule is `score > t`, which guarantees the budget even with saturated scores.
5. Report ROC-AUC, PR-AUC, recall/FPR/precision at both operating points, Brier and ECE,
   per corpus.
6. **Leave-one-source-out** cross-corpus evaluation as the generalisation estimate.

## Consequences
* ✅ Metrics answer the operational question: how many attacks are caught at an acceptable false-alarm cost?
* ✅ Cross-corpus results make the limits of public data visible instead of hiding them.
* ⚠️ Training takes ~5× longer because of the cross-corpus folds. Use `configs/quick.yaml` to iterate.
