"""Rate-limit dependencies.

Two factories rather than one configurable dependency, because the
fail-open/fail-closed split is a *policy* decision per endpoint class
(`hld.md` §6) and making it a parameter invites someone to pass the wrong
one. An endpoint picks the limiter that matches its risk profile, and the
choice is visible in the route signature.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Request

from app.domain.errors import AppError
from app.infrastructure.logging import get_logger

_log = get_logger("app.api.rate_limit")


class RateLimitExceededError(AppError):
    """Mapped to 429 at the API edge."""

    code = "rate_limit_exceeded"


def _client_key(request: Request, bucket: str) -> str:
    # Keyed by IP for unauthenticated endpoints. Behind a proxy this must
    # become the proxy's forwarded-for value, and that is only trustworthy
    # once the proxy is configured to strip client-supplied headers — until
    # then, trusting X-Forwarded-For would let anyone reset their own limit.
    client_host = request.client.host if request.client else "unknown"
    return f"ratelimit:{bucket}:{client_host}"


def rate_limit(*, bucket: str, fail_closed: bool) -> Callable[[Request], None]:
    """Build a dependency that counts this request against `bucket`."""

    def dependency(request: Request) -> None:
        limiter = getattr(request.app.state, "rate_limiter", None)
        if limiter is None:
            # No limiter configured (unit tests without Redis). Fail open
            # loudly rather than 500 — the endpoint's own auth still applies.
            _log.warning("rate_limit.not_configured", bucket=bucket)
            return

        settings = request.app.state.settings
        limit = (
            settings.auth_rate_limit_per_minute
            if bucket == "auth"
            else settings.upload_rate_limit_per_minute
        )

        decision = limiter.check(
            key=_client_key(request, bucket),
            limit=limit,
            window_seconds=60,
            fail_closed=fail_closed,
        )
        if not decision.allowed:
            _log.warning(
                "rate_limit.exceeded",
                bucket=bucket,
                limit=decision.limit,
                observed=decision.current,
            )
            raise RateLimitExceededError("too many requests; please slow down")

    return dependency
