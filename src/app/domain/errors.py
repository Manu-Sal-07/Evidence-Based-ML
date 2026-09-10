"""Typed domain errors.

Deliberately transport-agnostic: nothing here knows what an HTTP status code
is. The same `NotFoundError` must be mappable to a 404, a CLI exit code, or
an RPC status without the domain caring which — so the mapping lives at the
API edge (`app.api.errors`), not on the exception. `domain/` importing HTTP
concepts is exactly what the import-linter contract exists to prevent.

`code` is the stable, machine-readable contract a client switches on;
`message` is human-readable and may be reworded freely. Both are assumed to
reach the client, so neither may ever carry SQL, stack traces, or internal
identifiers — that context belongs in the structured log, keyed by
correlation ID.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar


class AppError(Exception):
    """Base for every deliberate, expected failure in this system.

    Anything that escapes as a bare `Exception` is a bug, and is reported to
    the client as a generic 500 with no detail.
    """

    code: ClassVar[str] = "internal_error"

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})


class NotFoundError(AppError):
    """A resource does not exist, or the caller may not know that it does.

    Authorization failures on another user's resource are reported as this,
    not as a permission error: telling an attacker "403" confirms the row
    exists and turns an IDOR probe into a working enumeration oracle.
    """

    code: ClassVar[str] = "not_found"


class AuthenticationError(AppError):
    """The caller's identity could not be established.

    Deliberately carries no detail about *why*: distinguishing "no such user"
    from "wrong password", or "expired" from "forged", hands an attacker a
    free oracle.
    """

    code: ClassVar[str] = "authentication_failed"


class AuthorizationError(AppError):
    """The caller is known but not permitted to perform this action.

    Only for operations where the resource's existence is already known to
    the caller. Attempting to reach *another user's* resource must raise
    `NotFoundError` instead — see the note there.
    """

    code: ClassVar[str] = "forbidden"


class ConflictError(AppError):
    """The request collides with existing state (duplicate name, replayed
    idempotency key, concurrent update)."""

    code: ClassVar[str] = "conflict"


class InvalidInputError(AppError):
    """Input is well-formed but semantically wrong for this operation.

    Schema-level violations are caught by Pydantic before reaching here.
    """

    code: ClassVar[str] = "invalid_input"


class ServiceUnavailableError(AppError):
    """A dependency this operation requires is down.

    Distinct from an internal error: it is retryable, and the client is told
    so. Raised by readiness checks and by adapters that cannot reach
    Postgres, MinIO, or the LLM provider.
    """

    code: ClassVar[str] = "service_unavailable"
