"""Engine, session factory, and the connection-liveness probe.

One `Engine` per process, created at startup and disposed at shutdown. The
`Engine` owns the connection pool; creating one per request would defeat the
entire point of pooling by paying TCP + TLS + Postgres backend-fork costs on
every call.

SQLAlchemy and psycopg exceptions are translated into domain errors here and
never allowed to escape this layer — an `application/` service catching
`OperationalError` would be reaching through the port it is supposed to be
insulated by.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.domain.errors import ServiceUnavailableError
from app.infrastructure.metrics import DB_QUERY_DURATION_SECONDS

# The key `before`/`after` share, stashed on the connection's own info dict
# rather than a module-level variable — a global would be a single shared
# clock read by every connection in the pool, handing back the wrong
# statement's duration the moment two queries overlap, which under any real
# concurrency is always.
_TIMER_KEY = "metrics_query_started_at"


def create_db_engine(settings: Settings) -> Engine:
    engine = create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        pool_recycle=settings.db_pool_recycle_seconds,
        pool_pre_ping=settings.db_pool_pre_ping,
        connect_args={"connect_timeout": settings.db_connect_timeout_seconds},
    )
    _instrument(engine)
    return engine


def _instrument(engine: Engine) -> None:
    """Wire DB query duration into the shared histogram (CONTEXT.md §69).

    Event hooks on the engine rather than a wrapper around every repository
    call — this is what makes the metric cover every query any repository
    ever issues, present or future, without a second thing to remember at
    each new call site the way a decorator per method would need.
    """

    @event.listens_for(engine, "before_cursor_execute")
    def _before(
        conn: Any, cursor: Any, statement: Any, params: Any, context: Any, executemany: Any
    ) -> None:
        conn.info.setdefault(_TIMER_KEY, []).append(time.perf_counter())

    @event.listens_for(engine, "after_cursor_execute")
    def _after(
        conn: Any, cursor: Any, statement: Any, params: Any, context: Any, executemany: Any
    ) -> None:
        started = conn.info.get(_TIMER_KEY)
        if not started:  # pragma: no cover - defensive; before always fires first
            return
        DB_QUERY_DURATION_SECONDS.observe(time.perf_counter() - started.pop())


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    # expire_on_commit=False: with it on, touching any attribute after a
    # commit silently emits another SELECT, turning one logical write into an
    # unpredictable number of round-trips inside a request.
    return sessionmaker(bind=engine, expire_on_commit=False)


def check_database_connection(engine: Engine) -> None:
    """Raise `ServiceUnavailableError` if Postgres cannot serve a query.

    Deliberately executes a real statement rather than just checking out a
    connection: with `pool_pre_ping` off, a pooled connection can look alive
    and fail on first use.
    """
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("database is not reachable") from exc
