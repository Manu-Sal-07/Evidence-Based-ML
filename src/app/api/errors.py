"""Domain errors → HTTP, in one place.

This is the only module allowed to know that a `NotFoundError` is a 404. The
mapping lives here rather than on the exception so `domain/` stays
transport-agnostic (see `app.domain.errors`).

Two invariants:

- Every error response has the same envelope, so a client never has to guess
  which shape it got.
- Nothing internal escapes. Unhandled exceptions become a generic 500; the
  real cause goes to the log with the correlation ID, which is how you
  connect a user's "I got an error" to a stack trace without ever putting a
  stack trace on the wire.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic_core import to_jsonable_python
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.dependencies.rate_limit import RateLimitExceededError
from app.domain.errors import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.infrastructure.logging import get_logger

_STATUS_BY_ERROR_TYPE: dict[type[AppError], int] = {
    AuthenticationError: 401,
    AuthorizationError: 403,
    NotFoundError: 404,
    ConflictError: 409,
    InvalidInputError: 422,
    RateLimitExceededError: 429,
    ServiceUnavailableError: 503,
}
_RETRY_AFTER_SECONDS = "5"

_log = get_logger("app.api.errors")


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def status_code_for(error: AppError) -> int:
    """Walks the MRO so a subclass inherits its parent's status."""
    for klass in type(error).__mro__:
        if klass in _STATUS_BY_ERROR_TYPE:
            return _STATUS_BY_ERROR_TYPE[klass]
    return 500


def _correlation_id(request: Request) -> str | None:
    return getattr(request.state, "correlation_id", None)


def _render(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=details or {},
            correlation_id=_correlation_id(request),
        )
    )
    headers: dict[str, str] | None = None
    if status_code == 503:
        headers = {"Retry-After": _RETRY_AFTER_SECONDS}
    elif status_code == 401:
        # RFC 9110 §11.6.1: a 401 without this is not a well-formed challenge.
        headers = {"WWW-Authenticate": "Bearer"}
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


async def handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AppError):
        raise exc
    status_code = status_code_for(exc)
    log_event = "request.failed" if status_code >= 500 else "request.rejected"
    _log.warning(
        log_event,
        error_code=exc.code,
        status_code=status_code,
        path=request.url.path,
        exc_info=status_code >= 500,
    )
    return _render(
        request,
        status_code=status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
    )


async def handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    # Pydantic's raw errors can contain the submitted input; `errors()` output
    # is echoed back deliberately because it tells the caller which field is
    # wrong, but the exception's own repr is never used.
    #
    # **`to_jsonable_python`, not a bare `exc.errors()`.** A `@model_validator`
    # that raises a plain `ValueError` (`api/routes/projects.py`'s
    # `UpdateProjectRequest`, first one in this codebase to do so) puts that
    # *exception object* in `errors()[i]["ctx"]["error"]` — not its message,
    # the object itself. `JSONResponse` shells out to stdlib `json.dumps`,
    # which cannot serialize an exception, and the request that triggered the
    # 422 got a 500 instead: a validation failure turning into an unhandled
    # crash, found while adding week 15's first custom validator. This is
    # pydantic-core's own answer to "how do I make `errors()` JSON-safe" —
    # it recurses through the structure and stringifies whatever a bare
    # `json.dumps` cannot handle, exceptions included.
    return _render(
        request,
        status_code=422,
        code="invalid_input",
        message="Request validation failed.",
        details={"errors": to_jsonable_python(exc.errors(), serialize_unknown=True)},
    )


async def handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    # Starlette raises these for routing-level failures (404, 405). Without
    # this handler they'd bypass the envelope every other error uses.
    return _render(
        request,
        status_code=exc.status_code,
        code="http_error",
        message=str(exc.detail),
    )


async def handle_pool_exhausted(request: Request, exc: Exception) -> JSONResponse:
    """A saturated connection pool is overload, not a bug: 503 + Retry-After.

    `QueuePool limit of size N overflow M reached` surfaces as
    `sqlalchemy.exc.TimeoutError`. The week-12 load test showed it is the real
    ceiling (the 10-connection pool, not the 40-thread threadpool), and it was
    leaking out as a 500 `internal_error` - which tells a client and any
    load balancer "the server is broken" rather than "back off and retry".
    The message stays generic: pool sizes are internal detail.
    """
    if not isinstance(exc, PoolTimeoutError):
        raise exc
    _log.warning("request.pool_exhausted", path=request.url.path, exc_info=exc)
    return _render(
        request,
        status_code=503,
        code="service_unavailable",
        message="The service is temporarily overloaded. Retry shortly.",
    )


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    _log.error(
        "request.unhandled_exception",
        path=request.url.path,
        exc_info=exc,
    )
    return _render(
        request,
        status_code=500,
        code="internal_error",
        message="An internal error occurred.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, handle_app_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, handle_http_exception)
    app.add_exception_handler(PoolTimeoutError, handle_pool_exhausted)
    app.add_exception_handler(Exception, handle_unexpected_error)
