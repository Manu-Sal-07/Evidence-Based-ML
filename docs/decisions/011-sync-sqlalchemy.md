# ADR-011 — Sync SQLAlchemy in both processes, not async

**Status:** Accepted · 2026-09-09

## Context
Week 1 wires the first database access, and the choice of sync vs. async SQLAlchemy fixes the signature of every repository and every endpoint written from here on. Reversing it later is a rewrite of the entire data-access layer, so it is decided once, here.

The two processes have very different profiles. The `api` process does short CRUD round-trips, auth checks, job enqueues, and streams uploads. The `worker` process does pandas profiling (CPU-bound, seconds), LLM calls (I/O, seconds to tens of seconds), and supervision of sandbox containers (I/O, minutes).

## Options
1. **Sync everywhere** — sync `Engine`/`Session` with psycopg3; `def` endpoints, which FastAPI runs in its threadpool.
2. Async everywhere — `AsyncEngine` with psycopg3's async mode; `async def` endpoints throughout.
3. Hybrid — async in `api`, sync in `worker`.

## Decision
Option 1.

## Why
**Option 3 is rejected outright on duplication.** SQLAlchemy provides no sync/async bridge, so every repository would exist twice, in two flavours that must not drift. Duplicating the data-access layer is the last thing a solo twelve-week project can afford, and it buys per-process optimisation we have no measurement to justify.

Between 1 and 2, the deciding argument is that **every library this system depends on has a first-class sync path and several have no async path at all**: pandas, scikit-learn, the Docker SDK, and LangGraph's `PostgresSaver`. Under async, each of those has to be pushed through `asyncio.to_thread` or it stalls the event loop for every other in-flight request — so the async design ends up using threads anyway, with an extra failure mode (one forgotten blocking call degrades the whole process) and materially harder debugging and test fixtures.

The worker gains nothing from async: its work is genuinely blocking, and it scales by running more processes (ADR-001), not by multiplexing one.

Finally, and per `Claude.md` §4.5: **there is no measurement showing we need async.** Choosing it now would be optimising against an imagined load profile. Sync is the simpler system, and the simpler system is the one whose failure modes we can actually reason about.

## Consequences
- **Accepted cost, stated plainly:** FastAPI runs `def` endpoints in a threadpool (default ~40 threads). Each in-flight request holds a thread for its whole duration, so a burst of concurrent 100 MB uploads can saturate it. This is a throughput ceiling, not a correctness or security problem, and it is **unmeasured** — week 12's load test measures it honestly, including if we turn out to be wrong.
- If that ceiling is hit, the fix is bounded rather than architectural: make the upload endpoint alone `async def` and push its database work through `run_in_threadpool`. One endpoint changes, no repository does.
- Blocking calls must never appear inside an `async def` handler. `readyz` carries a comment saying exactly this, because the one-word change from `def` to `async def` would block the loop for the full `connect_timeout` on every probe.
- Pool sizing becomes a first-class configuration concern rather than a default: every process holds up to `db_pool_size + db_max_overflow` connections against Postgres' shared `max_connections`. See `src/app/config.py`.
- Timeouts must be explicit, because a blocked thread is a consumed thread. Measured during week 1: with libpq's default of no `connect_timeout`, an unreachable Postgres made `/readyz` hang for ~130 seconds per probe.

## Revisit when
A measured load test shows threadpool saturation — not connection-pool saturation, which is a different and separately tunable ceiling — under a request pattern we actually expect. The realistic trigger is many concurrent long uploads, not high request volume. Revisiting means an ADR that supersedes this one, and the migration path is per-endpoint, starting with uploads.
