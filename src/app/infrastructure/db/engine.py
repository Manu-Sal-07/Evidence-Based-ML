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

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.domain.errors import ServiceUnavailableError


def create_db_engine(settings: Settings) -> Engine:
    return create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        pool_recycle=settings.db_pool_recycle_seconds,
        pool_pre_ping=settings.db_pool_pre_ping,
        connect_args={"connect_timeout": settings.db_connect_timeout_seconds},
    )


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
