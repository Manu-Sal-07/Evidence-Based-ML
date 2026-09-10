"""Liveness and readiness.

These answer two different questions and must not be merged:

- `/healthz` — "is this process alive?" It checks nothing external. If it
  fails, the right response is to restart the process.
- `/readyz` — "should traffic be routed here right now?" It checks
  dependencies. If it fails, the right response is to stop routing here and
  try again shortly; restarting would not help, because the problem is
  Postgres, not this process.

Conflating them is a genuine outage amplifier: point a liveness probe at a
dependency check and a brief database blip restarts every API process at
once, turning a recoverable degradation into a cold-start stampede.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import Engine

from app.api.dependencies.db import get_engine
from app.infrastructure.db.engine import check_database_connection

router = APIRouter(tags=["health"])


class LivenessResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    checks: dict[str, str]


@router.get("/healthz", response_model=LivenessResponse)
def healthz() -> LivenessResponse:
    return LivenessResponse(status="ok")


# `def`, not `async def`: the readiness check makes a blocking driver call,
# and inside an async endpoint that would stall the event loop for every
# other in-flight request. Sync endpoints run in the threadpool instead.
@router.get("/readyz", response_model=ReadinessResponse)
def readyz(engine: Annotated[Engine, Depends(get_engine)]) -> ReadinessResponse:
    # Raises ServiceUnavailableError, which the API edge maps to 503 with a
    # Retry-After header (hld.md §6).
    check_database_connection(engine)
    return ReadinessResponse(status="ready", checks={"postgres": "ok"})
