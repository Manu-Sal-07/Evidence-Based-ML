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
