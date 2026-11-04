# ADR-0003: Linear + GBDT + NB ensemble on TF-IDF. TensorFlow/LSTM dropped

**Status:** Accepted · **Date:** 2026-11-04

## Context
v0 trained LightGBM, Naive Bayes and a Keras LSTM. The LSTM used deprecated Keras
preprocessing APIs, required TensorFlow (~600 MB), was trained on a single corpus
(Nazario, which contains phishing only), and could not explain its predictions.

## Decision
* Candidates: **logistic regression** (word + char TF-IDF + signals), **LightGBM**,
  **Complement NB** and a **soft-voting ensemble**. They are selected on validation recall
  at the quarantine threshold.
* Drop TensorFlow. Deep representations enter where they add the most value, which is
  **semantic search**, via optional multilingual sentence-transformers.
* Transformer fine-tuning (e.g. DistilBERT/CamemBERT) is future work. It is warranted once
  data is modern and multilingual enough to beat the 0.99+ ROC-AUC linear baseline in
  *cross-corpus* evaluation.

## Consequences
* ✅ Training in minutes on a CPU, millisecond inference, exact attributions.
* ✅ Core image without PyTorch/TensorFlow.
* ⚠️ Bag-of-n-grams models ignore long-range word order. Mitigated by char n-grams,
  engineered signals and the rule layer.
