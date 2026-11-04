# 🗃️ Data: corpora, cleaning and pitfalls

Download instructions are in [`data/README.md`](../data/README.md). This page explains
the decisions behind the data pipeline (`src/phishguard/datasets/corpora.py`).

## Canonical schema

| Column | Type | Notes |
|---|---|---|
| `id` | str | 16-hex content fingerprint, stable across Polars/Python versions |
| `source` | str | corpus name: `ceas_08`, `enron`, `ling`, `nazario`, `nigerian_fraud` |
| `label` | int8 | 1 = malicious (spam / phishing / fraud), 0 = legitimate |
| `subject`, `body` | str | raw text; HTML bodies are kept as-is and parsed by the preprocessor |
| `sender`, `receiver`, `date` | str | empty for corpora without headers (Enron, Ling) |

## Cleaning results (from `emails.report.json`)

| Corpus | Raw | Clean | Legitimate | Malicious |
|---|---:|---:|---:|---:|
| ceas_08 | 39,154 | 38,754 | 17,280 | 21,474 |
| enron | 29,767 | 29,379 | 15,434 | 13,945 |
| ling | 2,859 | 2,856 | 2,398 | 458 |
| nazario | 1,565 | 1,548 | 0 | 1,548 |
| nigerian_fraud | 3,332 | 3,271 | 0 | 3,271 |
| **total** | **76,677** | **75,808** | **35,112** | **40,696** |

869 duplicates removed (content-equivalent after case and punctuation folding),
0 label conflicts.

## Pitfalls handled explicitly

### 1. Duplicates → train/test leakage
The same spam is often sent to thousands of mailboxes. Without deduplication, copies end
up on both sides of the split, and test metrics measure memorisation. Fingerprints are
computed on *normalised* content, so `"Hello, World!"` and `"hello world"` collide.

### 2. Corpus identity → shortcut learning
Nazario and Nigerian Fraud contain **only** malicious mail. Enron and Ling have **no
headers**. Any feature that reveals the source corpus (header presence, tokenisation
style, date format) becomes a shortcut that does not exist in production. Mitigations:

* header-derived features are excluded from the learned model (rules use them instead);
* text normalisation removes the Enron/Ling tokenisation artefacts;
* evaluation is stratified by `source × label` and complemented by **leave-one-source-out**.

### 3. Mixed label semantics
"Spam" (unsolicited bulk mail) and "phishing" (credential or payment theft) overlap, but
they are not the same thing. The system is framed as *malicious vs. legitimate*. Per-corpus
metrics show where each kind of attack stands.

### 4. Class balance
The deduplicated set is 54 % malicious, far above any real inbox (typically < 1 % phishing
after gateway filtering). Consequences:

* precision at a fixed threshold is **optimistic** compared with production base rates;
* thresholds are therefore defined by **FPR on legitimate mail**, which does not depend on the base rate;
* the model card states the assumption.

### 5. Personal data
The corpora contain real names and addresses (Enron was released by FERC during an
investigation). Never paste corpus rows into issues. The project only commits hand-written samples.
