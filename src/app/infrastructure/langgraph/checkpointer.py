"""The Postgres checkpointer.

ADR-006 chose LangGraph for exactly one capability: durable checkpoint and
resume with a typed state object. This module is where that capability is
plugged in, and it is deliberately thin — the interesting decisions are about
*ownership* rather than about code.

**The tables are Alembic's, not the library's.** `PostgresSaver.setup()` would
create them, and in tests it may. In production it must not: migration
`d3a71b8c05f2` owns that DDL so a fresh database is one `alembic upgrade head`,
the app needs no `CREATE TABLE` privilege at runtime, and a LangGraph upgrade
cannot silently rewrite the schema on the next deploy. Same reasoning that
gated `ensure_bucket()` to local-only in week 3.

**Its own connection pool, deliberately.** The checkpointer uses psycopg
directly through `ConnectionPool` rather than borrowing the SQLAlchemy engine.
Two reasons. The library wants a raw psycopg connection and would otherwise
need one unwrapped from SQLAlchemy on every call. More importantly, the graph
holds a checkpointer connection for the duration of a super-step while nodes
are simultaneously using repository sessions — sharing one pool would let a
graph run deadlock against itself by holding a connection while waiting for a
second one. Two small pools cannot do that.

The cost, stated rather than hidden: the process now holds
`db_pool_size + db_max_overflow + checkpointer_pool_size` connections against
Postgres' shared `max_connections`, and week 1's warning about that ceiling
being cluster-wide applies to the new pool too.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.domain.errors import ServiceUnavailableError
from app.infrastructure.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings

_log = get_logger("app.infrastructure.checkpointer")


def to_psycopg_dsn(database_url: str) -> str:
    """SQLAlchemy URL -> plain libpq DSN.

    `config.py` normalises everything to `postgresql+psycopg://` because
    SQLAlchemy needs the driver named. psycopg itself does not understand that
    prefix, so it is stripped here — one line, in the one place that needs it,
    rather than a second URL in configuration that could drift from the first.
    """
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@contextmanager
def checkpointer_pool(settings: Settings) -> Iterator[ConnectionPool]:
    """A short-lived pool for one graph session.

    A context manager because a worker process runs a graph and then exits,
    and a script does the same. Leaving a pool open past the run that needed
    it holds connections against a shared ceiling for no reason.
    """
    pool = ConnectionPool(
        conninfo=to_psycopg_dsn(settings.database_url),
        min_size=1,
        max_size=settings.checkpointer_pool_size,
        # psycopg's pipeline mode is off and autocommit is on because the
        # checkpointer manages its own transaction boundaries; wrapping its
        # statements in an outer transaction would make a checkpoint durable
        # only when some unrelated later commit succeeded.
        kwargs={"autocommit": True, "row_factory": _dict_row},
        open=False,
    )
    try:
        pool.open(wait=True, timeout=settings.db_connect_timeout_seconds)
    except Exception as exc:  # psycopg raises several unrelated types here
        raise ServiceUnavailableError("checkpoint store is not reachable") from exc

    try:
        yield pool
    finally:
        pool.close()


def build_checkpointer(pool: ConnectionPool, *, run_setup: bool = False) -> PostgresSaver:
    """Wrap a pool in a saver.

    `run_setup` defaults to **False**, and that default is the entire
    protection. It is passed `True` only by a test harness building a
    throwaway database without Alembic. A production process calling
    `setup()` would be doing schema management at boot with privileges it
    should not hold.

    Worth knowing precisely, since it is easy to assume otherwise: calling
    `setup()` against an Alembic-built database does **not** fail. LangGraph's
    DDL is all `IF NOT EXISTS`, so it re-runs harmlessly. The danger is not a
    crash — it is that the app needs `CREATE TABLE` privileges, and that a
    library upgrade would silently apply new DDL nobody reviewed.
    """
    saver = PostgresSaver(pool)  # type: ignore[arg-type]
    if run_setup:
        _log.warning("checkpointer.setup_invoked", reason="tests only; Alembic owns this DDL")
        saver.setup()
    return saver


def _dict_row(cursor: object) -> object:
    """psycopg's dict row factory, imported lazily.

    `PostgresSaver` expects mappings rather than tuples. Importing at call
    time keeps the psycopg import out of module scope, where it would run for
    anything that merely imports this module for `to_psycopg_dsn`.
    """
    from psycopg.rows import dict_row

    return dict_row(cursor)  # type: ignore[arg-type]
