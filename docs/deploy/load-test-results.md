# Load test results — week 12

Measured 2026-09-21/22 against the local stack. Every number here came out of
a run that is reproducible with `bash loadtest/run_matrix.sh`; nothing is
estimated, and where something could not be measured it says so.

`CLAUDE.md` §4.5: *no performance claim without a benchmark, a profile or an
`EXPLAIN ANALYZE`.* This file is that benchmark, and its most useful result
is that it **falsified a prediction the project had written down**.

---

## 1. What was under test

| | |
|---|---|
| API | one `uvicorn` process, no `--workers`, FastAPI `def` endpoints in the anyio threadpool (default 40 threads) |
| Database | PostgreSQL 16 in Docker, `db_pool_size=5`, `db_max_overflow=5`, `db_pool_timeout_seconds=5.0` → **10 connections maximum** |
| Endpoints | `GET /api/v1/projects` (weight 3) and `GET /api/v1/auth/me` (weight 1) — both authenticated reads |
| Client | Locust 2.46.6, single process, `wait_time = between(0.5, 2.0)` |
| Host | Windows 11, the same machine as the database and object store |

**Read-only, on purpose.** `hld.md` §8's target is "read API p95 < 200 ms",
and uploads/training are queued work measured by different means. Mixing them
would have produced one number describing two systems.

**Why every simulated user shares four pre-issued tokens.** The auth limiter
is 10 requests/minute/IP, so 250 users each logging in would have measured
the limiter, not the read path. See `loadtest/locustfile.py`'s docstring.

---

## 2. Results

| Users | client p50 | client p95 | client p99 | RPS | fail % | server p50 | server p95 | server p99 | CPU s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 15 ms | 22 ms | 2000 ms | 7.0 | 0.00 | 17.6 ms | 24.5 ms | 37.0 ms | 12.0 | 148 |
| 50 | 10 ms | 17 ms | 2100 ms | 36.2 | 0.00 | 13.6 ms | 24.1 ms | 30.4 ms | 31.7 | 153 |
| 100 | 12 ms | 27 ms | 2100 ms | 72.8 | 0.00 | 15.7 ms | 35.1 ms | 65.4 ms | 58.1 | 158 |
| **250** | **2200 ms** | **29000 ms** | **45000 ms** | **15.5** | **43.87** | 191.6 ms | ≥10000 ms | ≥10000 ms | 18.9 | 197 |

*`server_*` columns are read back out of the API's own
`http_request_duration_seconds` histogram via Prometheus. `≥10000 ms` is the
top finite bucket — the true value is above it, and the histogram cannot say
how far.*

**Up to 100 users the target is met comfortably**: p95 of 27 ms against a
200 ms budget, zero failures, and throughput scaling almost linearly
(7.0 → 36.2 → 72.8 RPS). **Between 100 and 250 users the system collapses.**

---

## 3. The collapse, and what causes it

Three signals say this is saturation rather than slowness:

1. **Throughput went *down*** — 72.8 RPS at 100 users, 15.5 RPS at 250.
   A merely slow system serves fewer requests per user, not fewer in total.
2. **CPU went *down*** — 58.1 s at 100 users, 18.9 s at 250. The process was
   not computing. It was waiting.
3. **43.87 % of requests returned HTTP 500**, not 503 or a timeout.

### The named cause

```
sqlalchemy.exc.TimeoutError:
QueuePool limit of size 5 overflow 5 reached, connection timed out, timeout 5.00
```

1260 occurrences in the API log during one reproduction run. The API holds at
most `db_pool_size + db_max_overflow` = **10 PostgreSQL connections**. Beyond
that, a request waits up to `db_pool_timeout_seconds` = 5 s for one, then
raises.

**Every authenticated request needs the database twice**: once because
`get_current_user` loads identity from the database on *every* request (week
2's deliberate choice, so revocation is immediate), and again for the
endpoint's own query. The connection is held for the duration of the request,
so as latency rises under contention, hold time rises with it — which is why
this collapses rather than degrades. It is a feedback loop, not a cliff:
waiting makes holds longer, longer holds make more waiting.

### Evidence it is the pool and not the threadpool

- The error names the pool explicitly and gives its configured size.
- The threadpool is 40; the pool is 10. The smaller ceiling is hit first.
- CPU falling under rising load is what blocked threads look like; threadpool
  exhaustion would queue requests *before* they consume a thread, not hold 40
  threads idle inside `pool.connect()`.

---

## 4. This falsifies ADR-011's prediction

ADR-011 accepted a cost and asked this test to check it:

> "FastAPI runs `def` endpoints in a threadpool (default ~40 threads)… a burst
> of concurrent 100 MB uploads can saturate it. This is a throughput ceiling…
> and it is **unmeasured** — week 12's load test measures it honestly,
> **including if we turn out to be wrong**."

And its revisit condition was specific:

> "A measured load test shows threadpool saturation — **not connection-pool
> saturation, which is a different and separately tunable ceiling**."

**It turned out to be wrong, in the useful direction.** The threadpool was
never the binding constraint. The connection pool is, and it binds at roughly
a quarter of the threadpool's capacity. The ADR named the right two
candidates and picked the wrong one, which is exactly what writing the
prediction down made discoverable.

No ADR is superseded by this. ADR-011's *decision* (sync SQLAlchemy) is
untouched — what changed is which of its two stated ceilings arrives first,
and that is a tuning fact, not an architecture one.

---

## 5. A real defect this exposed

**Pool exhaustion currently surfaces as `500 internal_error`.** It should be
`503` with `Retry-After`.

`sqlalchemy.exc.TimeoutError` is not mapped in the domain exception hierarchy,
so it falls through to the generic handler. That is wrong in a way that
matters operationally: a 500 says *this server has a bug*, and a client
retrying it is being irresponsible. A 503 says *this server is at capacity,
come back shortly*, and a client retrying it is behaving correctly. The
condition here is unambiguously the second.

The API did behave correctly in one respect worth recording: **no stack trace
or SQL reached the client.** Every failure returned the typed envelope
(`{"error": {"code": "internal_error", … "correlation_id": …}}`), as
`CLAUDE.md` §7 requires.

**Fix, not yet applied:** map `sqlalchemy.exc.TimeoutError` to the existing
`ServiceUnavailableError` at the edge, which already renders 503 +
`Retry-After` (`hld.md` §6). This is tracked in `01 roadmap.md`.

---

## 6. Bistability — why the same test gave two answers

The 250-user level was run twice against different process states:

| Run | Process state | RPS | fail % | p95 |
|---|---|---|---|---|
| Matrix | ~30k requests already served | 15.5 | 43.87 | 29000 ms |
| Reproduction | freshly started | 71.8 | 6.01 | 19000 ms |

Both failed with the same `QueuePool` error, so the diagnosis holds. But the
warm process failed **seven times more often**. Two shorter probes did not
reproduce it at all: 240 requests fired at once (all 200s) and 250 sustained
threads for 35 s against a fresh process (all 200s).

So the collapse needs *sustained* load, and it arrives sooner in a process
that has been working for a while. **This report does not claim to know why
the warm process is more fragile** — that was not measured, and the honest
options (pool churn, connection recycling, OS-level socket pressure) are
guesses until someone instruments them.

---

## 7. What to do about it

In order of cost:

1. **Map the timeout to 503** (§5). Minutes of work. Does not raise capacity,
   but stops the system lying about whose fault it is.
2. **Raise the pool.** 10 connections for a read-heavy API is very low.
   PostgreSQL's default `max_connections` is 100, shared across every API
   process, every worker and any open `psql`. Going to `pool_size=20,
   max_overflow=10` costs 30 connections per API process and should move the
   ceiling by roughly 3×. **Unmeasured — this is arithmetic, not a result**,
   and the honest next step is to re-run this matrix after changing it.
3. **Cut the per-request query count.** `get_current_user` costs a round trip
   on every authenticated request by design. A short-TTL identity cache would
   roughly halve pool pressure, at the cost of delaying revocation by the TTL
   — which week 2 explicitly refused. Not recommended without a reason
   stronger than throughput.
4. **More API processes.** `uvicorn --workers N` multiplies both ceilings, and
   multiplies connection usage by N against `max_connections`. This is the
   scaling axis ADR-001 assumed; it is untested here.

**Do not tune more than one of these at a time**, or the next run cannot
attribute the change.

---

## 8. Reproducing

```sh
docker compose up -d
uv run uvicorn app.api.main:create_app --factory --host 0.0.0.0 --port 8000
bash loadtest/run_matrix.sh
```

Writes `loadtest/results/summary.csv` plus Locust's per-level CSVs. The
runner samples CPU and RSS through PowerShell rather than `/metrics` because
`prometheus_client`'s `ProcessCollector` reads `/proc`, which does not exist
on Windows — so `process_cpu_seconds_total` and
`process_resident_memory_bytes` are simply absent on this host.

---

## 9. The 2-second tail at low concurrency

At 10–100 users, client p99 sits at ~2000 ms while the **server-side p99 is
37–65 ms**. The server never took two seconds. Roughly one request per
simulated user is affected, which points at connection establishment rather
than request handling — each Locust user opens a connection, and only its
first request pays.

It is called out because it would otherwise look alarming next to a 200 ms
target, and because it is the clearest argument in this document for
measuring both sides: a client-only load test would have reported a p99 of
2 s and sent someone hunting for a bug inside the API that was never there.
