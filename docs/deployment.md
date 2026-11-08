# 🚢 Deployment and operations

## Artifacts

| Artifact | Produced by | Contents |
| --- | --- | --- |
| `models/champion/` | `phishguard train` | `model.joblib` (full pipeline), `model_card.json` (metrics, thresholds, SHA-256, environment) |
| `models/index/` | `phishguard train` | `encoder.joblib`, `embeddings.npy`, `metadata.parquet`, `index.json` |
| `ghcr.io/<owner>/phishguard:<version>` | `release.yml` on tag `vX.Y.Z` | API image, multi-arch (amd64/arm64), SBOM + provenance |
| wheel / sdist | `uv build` | attached to the GitHub release |

The image contains **code only**. Models are mounted at runtime (`/models`), so code and
model versions are released independently. The model card records which code versions
trained it.

## Docker

```bash
docker build -t phishguard:local .
docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" phishguard:local
```

Image properties: multi-stage uv build, `python:3.13-slim` runtime, non-root UID 10001,
works with a read-only root filesystem, built-in `HEALTHCHECK`, JSON logs.

## Kubernetes (`deploy/k8s/`, Kustomize)

```bash
kubectl apply -k deploy/k8s
kubectl -n phishguard rollout status deploy/phishguard-api
kubectl -n phishguard port-forward svc/phishguard-api 8000:80
```

| Manifest | Purpose |
| --- | --- |
| `deployment.yaml` | init container syncs the model from **S3** into an `emptyDir`; API container read-only, non-root, all capabilities dropped; readiness `/ready`, liveness `/health`, startup probe |
| `configmap.yaml` | `PHISHGUARD_*` settings, model bucket/prefix, **pinned SHA-256** |
| `hpa.yaml` | CPU-based autoscaling 2 → 10 replicas |
| `pdb.yaml` | at least one replica during node drains |
| `networkpolicy.yaml` | ingress only from the namespace (mail gateway, UI) |
| `serviceaccount.yaml` | IRSA hook for read-only S3 access (no static keys) |
| `secret.example.yaml` | API key shape. Use External Secrets / Vault in real clusters |

Publish a model to S3:

```bash
aws s3 sync models/ s3://my-ml-artifacts/phishguard/1.0.0/ --exclude "demo/*"
jq -r .artifact_sha256 models/champion/model_card.json   # → PHISHGUARD_MODEL_SHA256
```

## CI/CD (GitHub Actions)

```mermaid
flowchart LR
    PR[push / PR] --> L[lint<br/>uv lock --check · ruff · basedpyright]
    PR --> T[tests<br/>py3.11–3.13 · ubuntu<br/>+ macOS on main<br/>coverage ≥ 85 %]
    L & T --> B[build<br/>uv build · wheel smoke test]
    L & T --> D[docker<br/>build · train demo model in container<br/>serve · curl /v1/analyze]
    TAG[tag vX.Y.Z] --> R[release<br/>version check · multi-arch image → GHCR<br/>SBOM + provenance · GitHub Release from CHANGELOG]
```

* `ci.yml`: every push and PR. The Docker job is a real end-to-end smoke test: it trains a
  demo model *inside* the image, serves it and calls the API.
* `release.yml`: on `v*.*.*` tags. It fails if the tag does not match `pyproject.toml`.
* `dependabot.yml`: weekly updates for uv, GitHub Actions and the Docker base image.

## Release checklist

1. Move *Unreleased* entries in `CHANGELOG.md` under a new version heading.
2. `uv version --bump minor` (or edit `pyproject.toml`), then commit.
3. `git tag v1.1.0 && git push --tags`. The release workflow does the rest.

## Operating the model

| Signal | Where | Action |
| --- | --- | --- |
| Verdict mix drifts (`phishguard_verdicts_total`) | Prometheus / Grafana | Investigate a new campaign or broken upstream parsing |
| `semantic_score` and `score` disagree often | API logs | Novel campaign: sample for analyst labelling |
| p95 latency up (`phishguard_request_seconds`) | Prometheus | Check oversized emails; scale the HPA |
| New labelled data | analyst queue | Retrain, compare with the champion on the same test split, promote via model card |
