"""FastAPI application factory.

Operational endpoints follow Kubernetes conventions:

* ``GET /health``: liveness. The process is up.
* ``GET /ready``: readiness. A model is loaded and traffic can be routed here.
* ``GET /metrics``: Prometheus metrics (request counts, verdicts, latency).
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.concurrency import run_in_threadpool

from phishguard import __version__
from phishguard.api.schemas import BatchIn, BatchOut, EmailIn, Health, SearchIn, SearchOut
from phishguard.domain import Prediction
from phishguard.service import AnalysisService, CallAnalysis, FeatureUnavailableError
from phishguard.settings import Settings, get_settings

log = logging.getLogger(__name__)


class Metrics:
    """Per-app Prometheus registry (isolated, so tests can create many apps)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "phishguard_http_requests_total",
            "HTTP requests",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.verdicts = Counter(
            "phishguard_verdicts_total",
            "Verdicts returned",
            ["verdict", "channel"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "phishguard_request_seconds", "Request latency", ["route"], registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
        )  # fmt: skip


def get_service(request: Request) -> AnalysisService:
    """Dependency: the loaded service, or 503 while no model is available."""
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Model not loaded. Train one with `phishguard train`.",
        )
    return svc


def require_api_key(request: Request) -> None:
    """Dependency: constant-time API-key check when ``PHISHGUARD_API_KEY`` is set."""
    settings: Settings = request.app.state.settings
    if settings.api_key is None:
        return
    supplied = request.headers.get("x-api-key", "")
    if not secrets.compare_digest(supplied, settings.api_key.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key")


# Module-level alias: FastAPI must be able to resolve it from the module globals
# because annotations are postponed (``from __future__ import annotations``).
Service = Annotated[AnalysisService, Depends(get_service)]


def create_app(settings: Settings | None = None, service: AnalysisService | None = None) -> FastAPI:
    """Build the API.

    Args:
        settings: Runtime settings (defaults to environment variables).
        service: Pre-built service (tests). Loaded from ``settings`` otherwise.
    """
    settings = settings or get_settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service
        if app.state.service is None:
            try:
                app.state.service = AnalysisService.from_settings(settings)
                log.info(
                    "model loaded: %s %s",
                    app.state.service.detector.name,
                    app.state.service.detector.version,
                )
            except FileNotFoundError as exc:
                log.warning("starting without a model (not ready): %s", exc)
        yield

    app = FastAPI(
        title="PhishGuard API",
        version=__version__,
        summary="Explainable phishing detection for email and voice messages.",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "analysis", "description": "Score and explain emails and voice messages."},
            {"name": "search", "description": "Semantic search over the labelled corpus."},
            {"name": "ops", "description": "Health, readiness, metrics and model card."},
        ],
    )
    app.state.settings = settings
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_bytes:
            return Response(
                "Request entity too large", status_code=status.HTTP_413_CONTENT_TOO_LARGE
            )
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        route = getattr(request.scope.get("route"), "path", request.url.path)
        metrics.requests.labels(request.method, route, str(response.status_code)).inc()
        metrics.latency.labels(route).observe(elapsed)
        response.headers["x-request-id"] = request_id
        response.headers["x-process-time-ms"] = f"{elapsed * 1000:.2f}"
        return response

    secured = [Depends(require_api_key)]

    def _record(prediction: Prediction, channel: str) -> Prediction:
        metrics.verdicts.labels(prediction.verdict.value, channel).inc()
        return prediction

    # ── Ops ───────────────────────────────────────────────────────────────────
    @app.get("/health", tags=["ops"])
    def health() -> Health:
        """Liveness probe."""
        return Health(status="ok")

    @app.get("/ready", tags=["ops"], responses={503: {"model": Health}})
    def ready(request: Request, response: Response) -> Health:
        """Readiness probe: 200 once a model is loaded."""
        svc: AnalysisService | None = getattr(request.app.state, "service", None)
        if svc is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return Health(status="not_ready")
        return Health(
            status="ready",
            model=svc.detector.name,
            model_version=svc.detector.version,
            semantic_index=svc.index is not None,
            speech_to_text=svc.transcriber is not None,
        )

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def prometheus() -> Response:
        """Prometheus exposition format."""
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/model", tags=["ops"], dependencies=secured)
    def model_card(svc: Service) -> dict[str, Any]:
        """The model card of the loaded artifact."""
        return svc.detector.card.model_dump(mode="json", exclude={"training_config"})

    # ── Analysis ──────────────────────────────────────────────────────────────
    @app.post("/v1/analyze", tags=["analysis"], dependencies=secured)
    def analyze(
        email: EmailIn,
        svc: Service,
        explain: Annotated[bool, Query(description="Return feature attributions.")] = True,
        similar: Annotated[bool, Query(description="Return nearest labelled neighbours.")] = True,
    ) -> Prediction:
        """Analyse an email submitted as JSON."""
        return _record(svc.analyze(email.to_domain(), explain=explain, similar=similar), "json")

    @app.post("/v1/analyze/batch", tags=["analysis"], dependencies=secured)
    def analyze_batch(batch: BatchIn, svc: Service) -> BatchOut:
        """Score up to ``PHISHGUARD_MAX_BATCH_SIZE`` emails in one call."""
        if len(batch.emails) > settings.max_batch_size:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"Batch larger than {settings.max_batch_size}",
            )
        predictions = svc.analyze_many([e.to_domain() for e in batch.emails])
        return BatchOut(predictions=[_record(p, "batch") for p in predictions])

    @app.post(
        "/v1/analyze/raw",
        tags=["analysis"],
        dependencies=secured,
        openapi_extra={
            "requestBody": {
                "content": {"message/rfc822": {"schema": {"type": "string"}}},
                "required": True,
            }
        },
    )
    async def analyze_raw(request: Request, svc: Service) -> Prediction:
        """Analyse a raw RFC 5322 message sent as the request body."""
        raw = await request.body()
        if len(raw) > settings.max_request_bytes:  # chunked uploads carry no Content-Length
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Message too large")
        if not raw.strip():
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Empty message")
        # Parsing and scoring are CPU-bound: run them in the threadpool so this
        # `async` endpoint never blocks the event loop (other requests keep flowing).
        return _record(await run_in_threadpool(svc.analyze_raw, raw), "raw")

    @app.post("/v1/analyze/eml", tags=["analysis"], dependencies=secured)
    async def analyze_eml(
        file: Annotated[UploadFile, File(description="An .eml file")], svc: Service
    ) -> Prediction:
        """Analyse an uploaded ``.eml`` file."""
        raw = await file.read(settings.max_request_bytes + 1)
        if len(raw) > settings.max_request_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File too large")
        return _record(await run_in_threadpool(svc.analyze_raw, raw), "eml")

    @app.post(
        "/v1/analyze/audio",
        tags=["analysis"],
        dependencies=secured,
        responses={501: {"description": "STT disabled"}},
    )
    async def analyze_audio(
        file: Annotated[UploadFile, File(description="Voice message / call recording")],
        svc: Service,
    ) -> CallAnalysis:
        """Transcribe a voice message (Speech-to-Text) and analyse it for vishing."""
        audio = await file.read(settings.max_request_bytes + 1)
        if len(audio) > settings.max_request_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File too large")
        try:
            # Speech-to-text takes seconds of CPU: never run it on the event loop.
            result = await run_in_threadpool(svc.analyze_audio, audio)
        except FeatureUnavailableError as exc:
            raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from exc
        _record(result.prediction, "voice")
        return result

    # ── Search ────────────────────────────────────────────────────────────────
    @app.post(
        "/v1/search",
        tags=["search"],
        dependencies=secured,
        responses={501: {"description": "No index"}},
    )
    def search(query: SearchIn, svc: Service) -> SearchOut:
        """Find labelled emails semantically similar to a text."""
        try:
            return SearchOut(results=svc.search(query.text, k=query.k))
        except FeatureUnavailableError as exc:
            raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from exc

    return app
