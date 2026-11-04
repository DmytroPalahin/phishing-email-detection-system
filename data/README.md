# 📂 Data

Raw corpora are **not committed**. They are third-party data, ~140 MB, under their own
licences. Only the small hand-written sample emails in `samples/` are versioned.

```
data/
├── raw/                 # ← put the downloaded CSVs here (git-ignored)
│   ├── ceas_08.csv
│   ├── enron.csv
│   ├── ling.csv
│   ├── nazario.csv
│   └── nigerian_fraud.csv
├── processed/           # ← `phishguard data build` output (git-ignored)
│   ├── emails.parquet
│   └── emails.report.json
└── samples/             # hand-written example emails used by docs, CLI and tests
    ├── phishing_paypal.eml
    ├── legit_meeting.eml
    └── callback_invoice_fr.eml
```

## Download

The five CSVs are distributed together as the Kaggle
[*Phishing Email Dataset*](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset)
(N. A. Alam). With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle datasets download -d naserabdullahalam/phishing-email-dataset -p data/raw --unzip
# then rename to lower case if needed, e.g.:
mv data/raw/CEAS_08.csv data/raw/ceas_08.csv
mv data/raw/Nigerian_Fraud.csv data/raw/nigerian_fraud.csv
```

Check the licence on the dataset page before redistributing. When you use the dataset, cite
the compilers:

> A. Al-Subaiey, M. Al-Thani, N. A. Alam, K. F. Antora, A. Khandakar, S. A. U. Zaman,
> *Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection*,
> arXiv:2405.11619, 2024.

## Corpora and what "label = 1" means

| Corpus | Era | Rows (raw) | Headers? | Positive class | Original reference |
|---|---|---:|:---:|---|---|
| `ceas_08` | 2008 | 39,154 | ✅ | spam / phishing | CEAS 2008 Live Spam Challenge |
| `enron` | 2000–2005 | 29,767 | ❌ | spam | Metsis et al., *Enron-Spam*, CEAS 2006 |
| `ling` | ~2000 | 2,859 | ❌ | spam | Androutsopoulos et al., *Ling-Spam*, 2000 |
| `nazario` | 2005–2017 | 1,565 | ✅ | phishing (only) | J. Nazario phishing corpus |
| `nigerian_fraud` | 1998–2007 | 3,332 | ✅ | advance-fee fraud (only) | Radev, CLAIR fraud collection, 2008 |

⚠️ **Label semantics differ.** "1" is *spam* in Enron/Ling/CEAS and *phishing* or *fraud* in
Nazario/Nigerian. The project therefore treats the task as **malicious vs. legitimate**
email and reports per-corpus and cross-corpus results. See [`docs/data.md`](../docs/data.md).

## Cleaning (`phishguard data build`)

1. Harmonise to the canonical schema `id, source, label, subject, body, sender, receiver, date`.
2. Fingerprint content (lower-cased, punctuation-insensitive SHA-1 of subject + body).
3. Drop fingerprints with **conflicting labels** (both copies: neither label can be trusted).
4. Drop remaining **duplicates** (keep first), so no copy of a test email sits in the training set.

The result is written to `processed/emails.parquet` (zstd) together with
`processed/emails.report.json`.
