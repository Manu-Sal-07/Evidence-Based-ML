"""The API application factory.

A factory, not a module-level `app = FastAPI()`, so tests can build an
instance with different settings and a different engine instead of
monkeypatching globals. `uvicorn app.api.main:create_app --factory` is the
production entry point.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import register_exception_handlers
from app.api.middleware import CorrelationIdMiddleware, MetricsMiddleware
from app.api.routes import (
    agent_runs,
    auth,
    datasets,
    evidence,
    executions,
    health,
    jobs,
    metrics,
    plans,
    profiles,
    projects,
    registry,
    skeptic,
)
from app.config import Settings, get_settings
from app.domain.errors import ServiceUnavailableError
from app.infrastructure.db.engine import create_db_engine, create_session_factory
from app.infrastructure.logging import configure_logging, get_logger
from app.infrastructure.redis.profile_cache import ProfileCache
from app.infrastructure.redis.rate_limiter import RateLimiter, create_redis_client
from app.infrastructure.storage.object_store import S3ObjectStore

_log = get_logger("app.api.main")


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()
    configure_logging(level=resolved.log_level, log_format=resolved.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Creating the engine does not open a connection — the pool is lazy.
        # That is deliberate: the API must start even when Postgres is down,
        # so it can report 503 on /readyz rather than crash-looping and
        # taking its own logs and health endpoint down with it.
        engine = create_db_engine(resolved)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.settings = resolved

        object_store = S3ObjectStore(resolved)
        app.state.object_store = object_store
        # Only in local dev. In production the bucket is provisioned by IaC
        # and the application's credentials may legitimately not hold
        # s3:CreateBucket — an app that tries to create its own bucket at
        # boot is doing infrastructure's job with the wrong permissions.
        try:
            if resolved.environment == "local":
                object_store.ensure_bucket()
        except ServiceUnavailableError:
            # Same rule as Postgres: object storage being down must not stop
            # the process from starting. Uploads will 503 until it returns,
            # which is a working error path rather than a crash-loop.
            _log.warning("api.startup.object_storage_unavailable", bucket=resolved.s3_bucket)
        redis_client = create_redis_client(resolved.redis_url)
        app.state.rate_limiter = RateLimiter(redis_client)
        # Same client as the rate limiter: both are Redis-as-cache duties
        # (ADR-004) and a second connection pool to the same server would
        # be cost with no benefit.
        app.state.profile_cache = ProfileCache(
            redis_client, ttl_seconds=resolved.profile_cache_ttl_seconds
        )
        _log.info(
            "api.startup",
            environment=resolved.environment,
            db_pool_size=resolved.db_pool_size,
            db_max_overflow=resolved.db_max_overflow,
        )
        try:
            yield
        finally:
            # Returns every pooled connection to Postgres. Skipping this
            # leaves backends held open until they time out server-side.
            engine.dispose()
            redis_client.close()
            _log.info("api.shutdown")

    app = FastAPI(
        title="Evidence-Driven ML",
        version="0.1.0",
        lifespan=lifespan,
        # The full API surface is a map for an attacker; publish it
        # everywhere except production.
        docs_url=None if resolved.environment == "production" else "/docs",
        redoc_url=None,
        openapi_url=None if resolved.environment == "production" else "/openapi.json",
    )

    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(MetricsMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(metrics.router)
    app.include_router(auth.router)
    app.include_router(projects.router)
    app.include_router(datasets.router)
    app.include_router(datasets.versions_router)
    app.include_router(profiles.router)
    app.include_router(plans.router)
    app.include_router(evidence.router)
    app.include_router(skeptic.router)
    app.include_router(agent_runs.router)
    app.include_router(jobs.router)
    app.include_router(executions.router)
    app.include_router(registry.router)
    return app
