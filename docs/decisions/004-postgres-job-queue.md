# ADR-004 — Postgres SKIP LOCKED job queue instead of Celery

**Status:** Accepted · 2026-09-06

## Context
Profiling, investigation runs and experiments must run outside the request/response cycle, survive worker crashes, be cancellable, and never execute twice.

## Options
1. Celery + Redis
2. arq / RQ (light Redis queues)
3. **Postgres table + `SELECT ... FOR UPDATE SKIP LOCKED`**

## Decision
Option 3. Redis stays, restricted to rate limiting and cache.

## Why
**The dual-write problem.** With an external broker, "insert the row, then publish the message" can half-succeed: the row exists and no job runs, or the job runs against a row that was rolled back. The standard fix is a transactional outbox — a table you poll. With the queue already in Postgres, the outbox *is* the queue, and enqueue happens in the same transaction as the domain write. This is the decisive argument.

Secondary: the failure semantics stay visible and inspectable. Leases, reapers, retry budgets and dead-lettering are written by hand, which is exactly the distributed-systems learning this project is for. `SELECT * FROM jobs WHERE status='RUNNING'` is a debugging superpower Celery does not give you.

## Consequences
- Polling latency, ~1s. Irrelevant for jobs measured in minutes. `LISTEN/NOTIFY` is available if it ever matters.
- Queue traffic shares the database's connection pool and write throughput. Fine at this scale; would need separating at high volume.
- We own the reaper, the retry policy and the dead-letter path. That is the point.
- Delivery is **at-least-once**; effectively-once comes from idempotent consumers (unique index on `executions.idempotency_key`).

## Revisit when
Sustained job rate makes queue traffic a measurable fraction of database load — realistically thousands per second, which is orders of magnitude away.
