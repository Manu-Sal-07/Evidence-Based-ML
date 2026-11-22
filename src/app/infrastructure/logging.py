"""Structured logging setup.

Two things this has to get right that a bare `structlog.configure()` does
not:

1. **Third-party logs go through the same pipeline.** uvicorn, SQLAlchemy
   and alembic log via the stdlib. Without `ProcessorFormatter` wiring them
   into structlog, half the output is JSON and half is plain text, which
   means no log ingester can parse the stream and the whole exercise is
   decorative.
2. **The correlation ID is bound to a contextvar, not passed around.**
   Every log line emitted while handling a request carries it without any
   call site having to remember to include it — which is the only version
   of this that survives contact with a real codebase.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import structlog

CORRELATION_ID_KEY = "correlation_id"

# An inbound X-Request-ID is attacker-controlled. Unvalidated, it is a log
# injection vector (newlines forging log entries) and an unbounded-memory
# one. Anything not matching this is discarded and replaced with our own.
_SAFE_CORRELATION_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def configure_logging(
    *, level: str = "INFO", log_format: Literal["json", "console"] = "json"
) -> None:
    """Idempotent: safe to call again in tests or on worker restart."""
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=True)
    )
    handler = logging.StreamHandler()
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            # Applied to records from stdlib loggers, which never went
            # through structlog's own processor chain.
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                renderer,
            ],
        )
    )

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.getLevelNamesMapping()[level])

    # uvicorn installs its own handlers; left alone, every line is emitted
    # twice — once formatted by uvicorn, once by us.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        stdlib_logger = logging.getLogger(name)
        stdlib_logger.handlers = []
        stdlib_logger.propagate = True

    # Our own middleware logs every request with method, path, status,
    # duration and correlation ID — strictly more than uvicorn's access line,
    # which would otherwise double the log volume to say less. Protocol-level
    # failures that never reach the app still surface via uvicorn.error.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def new_correlation_id(inbound: str | None = None) -> str:
    """Reuse a caller-supplied ID only if it is safe to put in a log line."""
    if inbound and _SAFE_CORRELATION_ID.match(inbound):
        return inbound
    return uuid.uuid4().hex


def bind_correlation_id(correlation_id: str) -> None:
    structlog.contextvars.bind_contextvars(**{CORRELATION_ID_KEY: correlation_id})


def clear_correlation_id() -> None:
    """Must run at the end of every request.

    Contextvars survive in the thread/task that set them, and FastAPI's
    threadpool reuses threads — a stale ID would silently attach itself to
    the next unrelated request handled by that thread.
    """
    structlog.contextvars.unbind_contextvars(CORRELATION_ID_KEY)


@contextmanager
def correlation_scope(correlation_id: str) -> Iterator[None]:
    """Bind an ID for the duration of a block, and always unbind it.

    The worker's equivalent of the API middleware: a job gets a correlation ID
    the same way a request does, so every line a handler emits — including the
    graph's, several layers down — joins back to the row that triggered it.

    The `finally` is the whole reason this exists. Contextvars outlive the
    block that set them, and the worker loop runs every job on the same
    thread, so a leaked ID would quietly attach itself to the next unrelated
    job. Same failure `clear_correlation_id` prevents for the threadpool.
    """
    bind_correlation_id(correlation_id)
    try:
        yield
    finally:
        clear_correlation_id()


def current_correlation_id() -> str | None:
    """The ID bound for the current request or job, if any.

    For code that must *store* the ID rather than log it — an `agent_runs`
    row joins back to its job's log lines through this value.
    """
    value = structlog.contextvars.get_contextvars().get(CORRELATION_ID_KEY)
    return value if isinstance(value, str) else None


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.stdlib.get_logger(name)
