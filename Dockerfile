# syntax=docker/dockerfile:1.7
# ──────────────────────────────────────────────────────────────────────────────
# PhishGuard API image: multi-stage, uv-based, non-root, no build tools at runtime.
#
#   docker build -t phishguard .
#   docker build -t phishguard-ui --build-arg EXTRAS=ui .
#   docker run -p 8000:8000 -v "$PWD/models:/models:ro" phishguard
# ──────────────────────────────────────────────────────────────────────────────
ARG PYTHON_VERSION=3.13

# ── 1. Builder: resolve and install dependencies into /app/.venv ─────────────
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS builder
ARG EXTRAS=""
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first (cached layer, invalidated only by the lockfile).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project ${EXTRAS:+--extra $EXTRAS}

# Then the project itself, installed non-editable (src/ is not needed at runtime).
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable ${EXTRAS:+--extra $EXTRAS}

# ── 2. Runtime: slim Python + the virtualenv only ─────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
ARG VERSION=dev
LABEL org.opencontainers.image.title="phishguard" \
      org.opencontainers.image.description="Explainable phishing detection API (NLP, semantic search, STT)" \
      org.opencontainers.image.source="https://github.com/DmytroPalahin/phishing-email-detection-system" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}"

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PHISHGUARD_MODEL_DIR=/models/champion \
    PHISHGUARD_INDEX_DIR=/models/index \
    PHISHGUARD_LOG_JSON=true

WORKDIR /app
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status != 200)"]

ENTRYPOINT ["phishguard"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
