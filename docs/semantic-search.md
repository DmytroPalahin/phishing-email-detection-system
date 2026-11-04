# 🔎 Semantic analysis and semantic search

Classification answers *"is this malicious?"*. Semantic search answers *"what does this
look like?"*. Analysts trust that kind of evidence because they can check it.

## Encoders (`semantic/encoders.py`, `semantic/sbert.py`)

| Encoder | How | Pros | Cons |
|---|---|---|---|
| **LSA** (default) | TF-IDF → truncated SVD (256 dims) → L2-normalise | offline, CPU, no download, deterministic (encoder ≈ 49 MB, 53k × 256 float16 embeddings ≈ 27 MB) | bag-of-words: mostly monolingual, no word order |
| **Multilingual SBERT** (`embeddings` extra) | `paraphrase-multilingual-MiniLM-L12-v2` | captures paraphrase, **cross-lingual** (FR ↔ EN) | PyTorch dependency, slower |

**Latent Semantic Analysis** factorises the term-document matrix
$X \approx U_k \Sigma_k V_k^\top$. A document's embedding is its projection
$z = \Sigma_k^{-1} U_k^\top x$ (scikit-learn returns $X V_k$). Terms that co-occur
(e.g. *"password"*, *"verify"*, *"login"*) collapse onto the same latent dimensions. Two
emails can then be close without sharing exact words.

## Index (`semantic/index.py`)

* Built from the **training split only**, so test emails never appear as their own neighbours.
* Embeddings are stored as float16 (`embeddings.npy`), with metadata (`id`, `label`,
  `source`, `subject`) in Parquet. The encoder is pickled with its SHA-256 recorded in `index.json`.
* Search is exact cosine similarity, a single matrix product. Since vectors are
  unit-norm, $\cos(q, d) = q^\top d$.
* **kNN second opinion**:
  $s_{\text{kNN}} = \frac{\sum_i \max(\text{sim}_i, 0)\, y_i}{\sum_i \max(\text{sim}_i, 0)}$.
  It is independent of the classifier. When the two disagree strongly, the email is novel,
  so flag it for review.

```bash
uv run phishguard search "your parcel is waiting, pay the delivery fee" -k 5
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
     -d '{"text": "invoice overdue, call this number to cancel", "k": 3}'
```

## Campaign discovery (`semantic/campaigns.py`)

Attackers reuse templates, so a campaign is a dense region of the semantic space:

1. embed all phishing emails of the training split;
2. cluster them with **MiniBatch k-means** (k = 12 by default);
3. describe each cluster with **class-based TF-IDF** (as in BERTopic): the terms whose
   mean TF-IDF inside the cluster most exceeds their corpus-wide mean;
4. show the subjects closest to each centroid as examples.

```bash
uv run phishguard campaigns     # reads reports/metrics.json
```

Typical clusters on the public corpora: advance-fee / inheritance fraud, pharmacy spam,
replica watches, account-verification phishing, stock pump-and-dump, adult spam. That is
an unsupervised sanity check that the semantic space captures attack *intent*.

## Swapping in a vector database

`SemanticIndex` exposes `build / search / search_many / save / load`. Past about 10⁶ vectors,
put FAISS (IVF-PQ / HNSW), pgvector or OpenSearch k-NN behind the same interface. Nothing
else in the system changes.
