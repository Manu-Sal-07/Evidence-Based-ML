"""Prometheus metric definitions (CONTEXT.md §69).

One module holding every metric object, imported by whichever layer produces
the number — `api/middleware.py` for requests, `worker/loop.py` for the
queue, `sandbox/launcher.py` for sandbox outcomes, `infrastructure/db/engine.py`
for query latency, `infrastructure/redis/profile_cache.py` for the cache hit
rate. Centralising the *definitions* here, rather than declaring a metric at
each call site, is what stops two modules from independently inventing two
different names for the same fact.

**LLM metrics arrived in week 14.** They were deliberately absent until then:
ADR-010 shipped a port and a stub only, and a cost metric with no real
provider behind it would have read zero in production and something arbitrary
in a demo. Week 12 added two real adapters, which spent that reason. They are
emitted by `agents/metering.py::MeteredLLM` — the one boundary every model
call crosses — so a new call site cannot forget to be counted.

Metric names follow Prometheus's own naming convention — a `_total` suffix on
every counter, a base unit (`seconds`, `bytes`) with no prefix multiplier on
every histogram — so a query written against this project reads the same way
a query against any other Prometheus-instrumented service would.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# --- HTTP (api/middleware.py) --------------------------------------------------

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "HTTP requests received, by route template, method and status code.",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds, by route template and method.",
    ["method", "path"],
    # hld.md §8's own target is a p95 under 200ms for reads; the bucket
    # boundaries are chosen to resolve that specific claim rather than a
    # generic default curve that would lump everything under 250ms together.
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5, 5.0, 10.0),
)

# --- the job queue (worker/loop.py, ADR-004) -----------------------------------

JOBS_CLAIMED_TOTAL = Counter(
    "jobs_claimed_total",
    "Jobs claimed from the queue, by type.",
    ["job_type"],
)

JOB_DURATION_SECONDS = Histogram(
    "job_duration_seconds",
    "Time from claim to a terminal outcome, by job type and outcome.",
    ["job_type", "outcome"],
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
)

# A gauge with a callback (`set_function`) rather than a value someone
# remembers to `.set()` — "queue depth" is a fact about the table's current
# state, not an event, and computing it lazily on every scrape means it can
# never go stale between updates the way a manually-set gauge could.
QUEUE_DEPTH = Gauge(
    "queue_depth",
    "Jobs currently QUEUED and eligible to run (run_after <= now()).",
)

# --- the sandbox (sandbox/launcher.py, ADR-005) --------------------------------

SANDBOX_RUNS_TOTAL = Counter(
    "sandbox_runs_total",
    "Sandbox container runs, by exit reason (completed, oom_killed, timeout, nonzero_exit).",
    ["exit_reason"],
)

SANDBOX_RUN_DURATION_SECONDS = Histogram(
    "sandbox_run_duration_seconds",
    "Wall-clock duration of one sandbox container run.",
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0),
)

# --- the database (infrastructure/db/engine.py) --------------------------------

DB_QUERY_DURATION_SECONDS = Histogram(
    "db_query_duration_seconds",
    "Time from cursor execute to cursor result, per statement.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# --- the profile cache (infrastructure/redis/profile_cache.py) ----------------

PROFILE_CACHE_REQUESTS_TOTAL = Counter(
    "profile_cache_requests_total",
    "Profile cache lookups, by result (hit, miss, unavailable, corrupt).",
    ["result"],
)

# --- the LLM port (agents/metering.py, ADR-010) --------------------------------
#
# **No `investigation_id` label, anywhere.** Every distinct label value is a
# separate time series held in Prometheus's memory for as long as it is
# retained; an unbounded label (an id, a user, a prompt hash) grows that set
# without limit, and a metrics system that falls over is worse than one that
# is coarse. Per-investigation cost is a *record*, not a metric: it lives in
# `agent_runs`, where it can be joined, summed and kept. `tier` is bounded by
# `LLMRequest` itself; `model` is bounded by configuration.

LLM_REQUESTS_TOTAL = Counter(
    "llm_requests_total",
    "LLM completions attempted, by tier and outcome (ok, unavailable, error).",
    ["tier", "outcome"],
)

LLM_REQUEST_DURATION_SECONDS = Histogram(
    "llm_request_duration_seconds",
    "Wall-clock duration of one LLM completion, by tier.",
    ["tier"],
    # Wide on purpose: a hosted model answers in well under a second, a 3B
    # local model on a CPU in tens of seconds, and both are the reference
    # path for somebody (ADR-012).
    buckets=(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0),
)

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Tokens reported by the provider, by the model it reported and kind (prompt, completion).",
    ["model", "kind"],
)
