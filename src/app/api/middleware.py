"""Correlation ID + access logging, as raw ASGI.

Written as ASGI middleware rather than Starlette's `BaseHTTPMiddleware`
on purpose: `BaseHTTPMiddleware` re-wraps the request/response in anyio
streams, which interferes with true streaming bodies. ADR-007 requires
100 MB uploads to stream with constant memory, so the one piece of
middleware that touches *every* request must not be the thing that buffers
them.
"""

from __future__ import annotations

import time
from typing import Any

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.infrastructure.logging import (
    bind_correlation_id,
    clear_correlation_id,
    get_logger,
    new_correlation_id,
)
from app.infrastructure.metrics import HTTP_REQUEST_DURATION_SECONDS, HTTP_REQUESTS_TOTAL

REQUEST_ID_HEADER = "x-request-id"

_log = get_logger("app.api.access")


class CorrelationIdMiddleware:
    def __init__(self, app: ASGIApp, header_name: str = REQUEST_ID_HEADER) -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound = Headers(scope=scope).get(self.header_name)
        correlation_id = new_correlation_id(inbound)
        scope.setdefault("state", {})
        scope["state"]["correlation_id"] = correlation_id
        bind_correlation_id(correlation_id)

        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                headers.append((self.header_name.encode(), correlation_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            fields: dict[str, Any] = {
                "method": scope.get("method"),
                # Path only, never the query string: it routinely carries
                # tokens and other things that must not land in a log.
                "path": scope.get("path"),
                "status_code": status_code,
                "duration_ms": duration_ms,
            }
            _log.info("request.completed", **fields)
            # Contextvars outlive the request in a reused thread/task, so a
            # stale ID would attach itself to the next unrelated request.
            clear_correlation_id()


class MetricsMiddleware:
    """Request count and latency, labelled by route *template*, not path.

    Separate from `CorrelationIdMiddleware` rather than folded into it — one
    class measures for logs, one for metrics, and a class that did both would
    be doing two things because they happen to both start a timer.

    **Why the route template and not `scope["path"]`.** `/investigations/{id}`
    with a raw path label creates one time series per investigation that has
    ever been requested — unbounded cardinality that never stops growing, and
    the single most common way to accidentally take down a Prometheus server
    with your own instrumentation. Starlette resolves the match and writes
    `scope["route"]` into the *same* mutable scope dict this middleware was
    given, so reading it back after the inner app has run — not before — gets
    the template (`/api/v1/investigations/{investigation_id}/plans`) rather
    than the literal path. A request that matched nothing (a scanner probing
    random paths) is labelled `"unmatched"`, for the same cardinality reason.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.perf_counter() - started
            route = scope.get("route")
            path = route.path if route is not None else "unmatched"
            method = scope.get("method", "UNKNOWN")
            HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=str(status_code)).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration)
