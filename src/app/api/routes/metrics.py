"""`/metrics` — Prometheus scrape endpoint (CONTEXT.md §69).

Deliberately unauthenticated, matching how every Prometheus-instrumented
service does this: Prometheus itself has no way to carry a bearer token or a
cookie through a scrape config without extra machinery, so the universal
pattern is "expose the endpoint, restrict it at the network layer instead."
`docs/deploy/runbook.md` and the production reverse-proxy config are what
actually enforce that here — this route does not, and must not be mistaken
for a boundary.

What it is safe to expose without auth: request counts and latencies, queue
depth, sandbox exit-reason counts, cache hit rate, DB query latency
distributions. None of it is a user's data — no dataset content, no email, no
token — so the residual exposure if the network restriction ever lapsed is
operational detail, not a data breach.
"""

from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["observability"])


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
