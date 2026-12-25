"""Application factory."""

from __future__ import annotations

import hmac
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from starlette.exceptions import HTTPException as StarletteHTTPException

from empirica import __version__
from empirica.experiments import EXPERIMENTS
from empirica.hypotheses import HYPOTHESES
from empirica.learner import FAMILIES, available_families
from empirica.repair import REPAIRS
from empirica_server import routes_account, routes_data, routes_investigations, routes_monitoring
from empirica_server.db import Alert, Database, Job
from empirica_server.limits import BodyLimit
from empirica_server.logs import configure_logging
from empirica_server.schemas import Capabilities, Capability, Problem
from empirica_server.settings import Settings, get_settings
from empirica_server.storage import open_store

log = logging.getLogger("empirica.api")
# The interactive API page (development only) loads its scripts from a public CDN.
DOCS_POLICY = ("default-src 'self'; script-src 'unsafe-inline' https://cdn.jsdelivr.net; "
               "style-src 'unsafe-inline' https://cdn.jsdelivr.net; "
               "img-src data: https://fastapi.tiangolo.com")
Next = Callable[[Request], Awaitable[Response]]

MODALITIES = [
    Capability(modality="Tabular, binary classification", support="full", discover=True,
               diagnose=True, repair=True, monitor=True,
               note="Gradient boosting, random forest, logistic regression, PyTorch MLP."),
    Capability(modality="Time-series forecasting", support="partial", discover=True,
               diagnose=False, repair=False, monitor=False,
               note="Backtests, model comparison and detection of failing periods."),
    *(Capability(modality=m, support="predictions_only", discover=True, diagnose=False,
                 repair=False, monitor=True,
                 note="Upload predictions with metadata columns. Slices are found in the "
                      "metadata; raw inputs are not analysed.")
      for m in ("Text classification", "Image classification", "Graph classification",
                "LLM pass/fail evaluation"))]


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg)
        yield
        app.state.db.engine.dispose()

    app = FastAPI(title="EMPIRICA", version=__version__, lifespan=lifespan,
                  description="Find out why a model fails, by experiment.",
                  docs_url=None if cfg.environment == "production" else "/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None,
                  responses={c: {"model": Problem} for c in (401, 403, 404, 409, 422, 429)})
    app.state.settings, app.state.db = cfg, Database(cfg.database_url)
    app.state.store = open_store(cfg)
    registry = CollectorRegistry()
    requests = Counter("empirica_http_requests_total", "Requests", ["method", "route", "status"],
                       registry=registry)
    latency = Histogram("empirica_http_request_seconds", "Latency", ["route"], registry=registry)
    jobs = Gauge("empirica_jobs", "Jobs by status", ["status"], registry=registry)
    alerts = Gauge("empirica_open_alerts", "Unacknowledged alerts", registry=registry)

    @app.middleware("http")
    async def observe(request: Request, call_next: Next) -> Response:
        request.state.request_id = uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        if request.url.path == app.docs_url:
            route = request.url.path
        seconds = time.perf_counter() - start
        requests.labels(request.method, route, response.status_code).inc()
        latency.labels(route).observe(seconds)
        response.headers["x-request-id"] = request.state.request_id
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["x-frame-options"] = "DENY"
        response.headers["referrer-policy"] = "no-referrer"
        response.headers["cache-control"] = "no-store"
        response.headers["content-security-policy"] = DOCS_POLICY \
            if route.startswith("/api/docs") else "default-src 'none'"
        log.info("request", extra={"method": request.method, "route": route,
                                   "status": response.status_code,
                                   "milliseconds": round(seconds * 1000, 1),
                                   "request_id": request.state.request_id})
        return response

    def problem(request: Request, status: int, detail: Any,
                headers: Any = None) -> JSONResponse:
        return JSONResponse({"detail": detail, "request_id": getattr(
            request.state, "request_id", "")}, status, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem(request, exc.status_code, exc.detail, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Values are left out: they could be passwords.
        parts = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}"
                 for e in jsonable_encoder(exc.errors(), exclude={"input", "ctx"})]
        return problem(request, 422, "; ".join(parts))

    @app.exception_handler(IntegrityError)
    async def conflict(request: Request, exc: IntegrityError) -> JSONResponse:
        log.warning("conflicting change", extra={"request_id": request.state.request_id})
        return problem(request, 409, "someone changed this at the same time; reload and try again")

    @app.exception_handler(Exception)
    async def crash(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error", exc_info=exc,
                  extra={"request_id": getattr(request.state, "request_id", "")})
        return problem(request, 500, "internal error")

    @app.get("/healthz", tags=["system"])
    def alive() -> dict[str, str]:
        """The process is up."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["system"])
    def ready() -> dict[str, str]:
        """The database answers and has been migrated."""
        try:
            with app.state.db.session() as s:
                s.execute(text("SELECT version_num FROM alembic_version"))
        except Exception as exc:
            raise HTTPException(503, "database is unavailable or not migrated") from exc
        return {"status": "ready"}

    @app.get("/metrics", tags=["system"], include_in_schema=False)
    def metrics(request: Request) -> Response:
        sent = request.headers.get("authorization", "")
        if cfg.metrics_token and not hmac.compare_digest(
                sent.encode(), f"Bearer {cfg.metrics_token}".encode()):
            raise HTTPException(401, "metrics token required")
        with app.state.db.session() as s:
            counts = dict(s.execute(select(Job.status, func.count()).group_by(Job.status)).all())
            for status in ("queued", "running", "succeeded", "failed", "cancelled"):
                jobs.labels(status).set(counts.get(status, 0))
            alerts.set(s.scalar(select(func.count()).select_from(Alert).where(
                Alert.acknowledged_at.is_(None))) or 0)
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")

    api = APIRouter(prefix="/api/v1")

    @api.get("/capabilities", tags=["system"])
    def capabilities() -> Capabilities:
        """What this installation supports, stated per modality."""
        ready_families = available_families()
        return Capabilities(
            version=__version__, model_families=ready_families,
            family_defaults={n: c().to_dict() for n, c in FAMILIES.items()},
            modalities=MODALITIES,
            experiments=[{"name": e.name, "intervention": e.intervention, "control": e.control,
                          "cost": e.cost, "kind": str(e.kind),
                          "needs_people": e.name in ("audit_labels", "remeasure",
                                                     "acquire_train")}
                         for e in EXPERIMENTS.values()],
            hypotheses=[{"mechanism": str(h.mechanism), "claim": h.claim,
                         "predictions": {k: str(v) for k, v in h.predictions.items()}}
                        for h in HYPOTHESES.values()],
            repairs=[{"name": r.name, "category": r.category, "description": r.description}
                     for r in REPAIRS.values()],
            limits={"max_upload_mb": cfg.max_upload_mb, "max_rows": cfg.max_rows,
                    "max_columns": cfg.max_columns,
                    "max_active_jobs": cfg.max_active_jobs_per_user})

    for module in (routes_account, routes_data, routes_investigations, routes_monitoring):
        api.include_router(module.router)
    app.include_router(api)
    app.add_middleware(BodyLimit, max_upload_bytes=cfg.max_upload_mb << 20)
    return app
