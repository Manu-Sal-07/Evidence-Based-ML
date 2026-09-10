from __future__ import annotations

from fastapi import Request
from sqlalchemy import Engine


def get_engine(request: Request) -> Engine:
    """The process-wide engine, created once in the lifespan handler.

    Injected rather than imported so a test can build an app around a
    different engine without patching module globals.
    """
    engine: Engine = request.app.state.engine
    return engine
