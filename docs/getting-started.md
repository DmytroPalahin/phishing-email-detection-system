# 🚀 Getting started

This guide takes you from a fresh clone to a running, explainable phishing detector.
You need **[uv](https://docs.astral.sh/uv/)**. uv installs the right Python version for you.
On **macOS** you also need the OpenMP runtime used by LightGBM: `brew install libomp`.
Linux has it already (`libgomp1`), and the Docker image installs it.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# or: brew install uv
```

## 1. Clone and install (≈ 20 s)

```bash
git clone https://github.com/DmytroPalahin/phishing-email-detection-system.git
cd phishing-email-detection-system
uv sync            # creates .venv with the exact versions pinned in uv.lock
uv run phishguard --help
```

> **Why uv?** One tool replaces `pyenv` + `venv` + `pip` + `pip-tools`. It is 10–100× faster
> than pip, and `uv.lock` makes every install reproducible across machines and CI.
> See [ADR-0001](adr/0001-uv.md).

## 2. Try it in 60 seconds (no dataset needed)

```bash
uv run phishguard demo
```

This trains a small model on **synthetic** emails and analyses a sample phishing email.
You get the verdict, the rule indicators, the model's top features and the nearest
neighbours. Synthetic data is trivially separable: the demo shows how the system works,
not how accurate it is.

## 3. Train on the real corpora (≈ 15–20 min on a laptop)

1. Download the five CSVs (`CEAS_08`, `Enron`, `Ling`, `Nazario`, `Nigerian_Fraud`) from the
   [Kaggle *Phishing Email Dataset*](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset).
   See [`data/README.md`](../data/README.md).
2. Put them in `data/raw/` with lower-case names (`ceas_08.csv`, `enron.csv`, `ling.csv`,
   `nazario.csv`, `nigerian_fraud.csv`).
3. Build and train:

```bash
uv run phishguard data build                  # → data/processed/emails.parquet (deduplicated)
uv run phishguard train -c configs/train.yaml # → models/champion, models/index, reports/
cat reports/leaderboard.md
```

Iterating on features? `uv run phishguard train -c configs/quick.yaml` takes about 5 minutes and writes to `models/quick/`, so the champion stays untouched.

## 4. Analyse emails from the CLI

```bash
uv run phishguard predict data/samples/phishing_paypal.eml
uv run phishguard predict data/samples/callback_invoice_fr.eml
uv run phishguard predict --text "Your parcel is waiting, pay the fee at http://bit.ly/x" --json
uv run phishguard search "verify your account or it will be suspended" -k 5
uv run phishguard campaigns
```

## 5. Run the API

```bash
uv run phishguard serve            # http://127.0.0.1:8000/docs (interactive OpenAPI)
```

```bash
curl -s localhost:8000/v1/analyze -H 'content-type: application/json' -d '{
  "sender": "PayPal Security <security@paypa1-support.top>",
  "subject": "Urgent: verify your account",
  "body": "Your account will be suspended within 24 hours. Verify at http://198.51.100.7/login"
}' | jq '{verdict, score, indicators: [.indicators[].code]}'

curl -s localhost:8000/v1/analyze/raw --data-binary @data/samples/phishing_paypal.eml \
  -H 'content-type: message/rfc822' | jq .verdict
```

## 6. Optional extras

| Extra | Install | Enables |
|---|---|---|
| `stt` | `uv sync --extra stt` | `phishguard transcribe voicemail.wav`, `POST /v1/analyze/audio`, voicemail attachments in emails (`PHISHGUARD_STT_ENABLED=true`) |
| `embeddings` | `uv sync --extra embeddings` | Multilingual sentence-transformer semantic search (`semantic.encoder: sbert`) |
| `tracking` | `uv sync --extra tracking` | MLflow experiment tracking (`tracking.mlflow: true`) |
| `ui` | `uv sync --extra ui` | `phishguard ui`: Streamlit analyst console |

Try the voice channel on macOS without any recording:

```bash
uv sync --extra stt
say -o /tmp/vm.aiff "Hello, this is your bank's fraud department. Please read me the verification code we just sent you."
uv run phishguard transcribe /tmp/vm.aiff --stt-model base
```

## 7. Docker

```bash
docker compose up --build                 # API on :8000, ./models mounted read-only
docker compose --profile ui up --build    # + Streamlit console on :8501
```

## 8. Development workflow

```bash
make help        # every command
make hooks       # pre-commit (ruff) + pre-push (basedpyright, fast tests)
make check       # what CI runs: ruff + basedpyright + pytest with an 85 % coverage gate
```

Read [CONTRIBUTING.md](../CONTRIBUTING.md) before opening a pull request.

## Troubleshooting

<details>
<summary><b><code>ModuleNotFoundError: No module named 'phishguard'</code> on macOS (iCloud Drive)</b></summary>

If the project sits in an iCloud-synced folder (Desktop, Documents), iCloud sets the
`hidden` flag on files inside `.venv`. Recent Python versions (3.13+) **skip hidden `.pth`
files** for security, so the editable install silently disappears. Keep the virtualenv
outside iCloud:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/phishing-email-detection-system"   # add to ~/.zshrc
uv sync
# optional: keep `.venv` working for IDEs
rm -rf .venv && ln -s "$UV_PROJECT_ENVIRONMENT" .venv
```

Check with `ls -lO .venv/lib/python3.*/site-packages/*.pth`. The flags column must not say `hidden`.
</details>

<details>
<summary><b><code>Library not loaded: @rpath/libomp.dylib</code> (macOS)</b></summary>

LightGBM links against OpenMP without bundling it. Install it with `brew install libomp`.
PhishGuard then raises a clear `ImportError` instead of the raw `dlopen` error.
</details>

<details>
<summary><b>PyAV build errors when installing the <code>stt</code> extra</b></summary>

Delete stale environments and re-sync. `uv.lock` pins PyAV versions that ship wheels, so no
FFmpeg compilation is needed. PhishGuard decodes audio with the current PyAV API itself, because
faster-whisper's bundled decoder passes an argument that PyAV ≥ 15 removed.
</details>
