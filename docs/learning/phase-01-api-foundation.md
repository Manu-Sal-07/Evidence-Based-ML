# Phase 1 (week 1) — API foundation: learning notes

Interview-style Q&A from the week-1 session (config, structured logging, error
model, health/readiness, sync SQLAlchemy + pooling). Format per `Claude.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related questions.

Spaced-repetition answers from this session that extend earlier topics are
appended to `phase-00-scaffold.md` under their original entries, so each topic
stays in one place.

---

## 1. A missing connect timeout turns a dependency outage into thread exhaustion

**Where it appears:** `src/app/config.py`, `db_connect_timeout_seconds` (default 5,
`ge=2`), passed as `connect_args={"connect_timeout": ...}` in
`src/app/infrastructure/db/engine.py`. Regression guard: the `elapsed < 20`
assertion in `tests/unit/test_api_edge.py`.

**Interview answer (say this out loud):**
libpq waits indefinitely by default. Under a network partition where packets are
dropped rather than refused, a connection attempt sits in TCP SYN retransmission —
we measured 130 seconds before the driver gave up. Two things follow. First, the
load balancer's verdict is immediate: its probe timeout is 3s, so the *very first*
probe times out and the instance is ejected from rotation within a couple of probe
intervals — long before any thread pressure appears. Second, and worse, the probes
keep arriving every 5s and each occupies a threadpool thread for 130s. By Little's
Law that is a steady state of λ × W = 0.2 × 130 ≈ 26 of our 40 threads permanently
consumed by health checks alone, leaving 14 for real traffic — and any real request
that also touches the database joins the same queue. The instance is simultaneously
out of rotation and unable to recover, because even once Postgres returns, those
stuck threads unwind only as their individual waits expire. A 5-second
`connect_timeout` collapses W from 130s to 5s, which drops the steady state to one
thread and makes `/readyz` answer 503 while the probe is still listening.

**Common mistakes:**
- Assuming the pool fills before the load balancer reacts. It is the other way
  round: ejection happens in seconds, exhaustion builds over minutes.
- Reasoning as though nothing ever completes ("all 40 threads block"). Threads do
  free up at 130s each; the correct model is arrival rate versus service rate, which
  is why Little's Law is the right tool.
- Treating "connection refused" and "packets dropped" as the same failure. Refused
  returns instantly; dropped is the one that hangs, and it is the one that happens
  during a real partition or a misconfigured security group.

**Related questions:** What is the equivalent unbounded wait for a query that has
already been issued (`statement_timeout`), and why is a pooled connection stuck in a
long query worse than one stuck connecting? If you only had one knob, would you set
`connect_timeout` or shrink the threadpool, and why?

**Session record:**
- *Question asked:* 3am incident — Postgres unreachable via packet-dropping partition, LB probes `/readyz` every 5s with a 3s timeout, 40 threadpool threads. State of the process two minutes in, before the fix? What does the LB conclude, and what happens to a user request arriving then?
- *Answer given:* "Probing every 5s consumes one thread per probe. Without a connect_timeout, socket creation hangs on TCP handshake. Within ~200 seconds, all 40 threads in FastAPI's ThreadPoolExecutor are blocked waiting on dead DB socket connections. Any user request reaching the instance hangs indefinitely in FastAPI's threadpool queue and eventually times out (504)."
- *Grade:* Pass, with one gap. Mechanism, thread accumulation, and the user-visible 504 are all correct, and correctly distinguished the handshake hang from a refused connection. Missing: the load balancer's conclusion, which the question asked for explicitly — it ejects the instance within seconds, from the first timed-out probe, not at the 200s mark. Also refine the arithmetic: threads do free at ~130s each, so the steady state is ~26 of 40 (Little's Law), not full exhaustion — the pool is crippled either way, but the model matters.

---

## 2. Liveness and readiness answer different questions

**Where it appears:** `src/app/api/routes/health.py` — `/healthz` checks nothing
external; `/readyz` calls `check_database_connection` and surfaces 503 +
`Retry-After` via the error mapping in `src/app/api/errors.py`.

**Interview answer (say this out loud):**
Liveness answers "is this process broken in a way only a restart fixes?" Readiness
answers "should traffic come here right now?" If liveness checks a dependency, then a
40-second Postgres failover fails liveness on every instance at once and the
orchestrator restarts the entire fleet simultaneously. The restarted containers fail
liveness again — Postgres is still failing over — so the fleet enters
CrashLoopBackOff, and that backoff is exponential: instances can be sitting in a
multi-minute backoff window *after* the database is already healthy, which is the
precise sense in which this is worse than having no liveness probe at all. With no
probe, the fleet would simply have served 503s for 40 seconds and resumed. There is a
second cost: a restart destroys in-flight requests, warm pools and local state,
whereas a readiness failure leaves the process alive, still logging, still able to
serve endpoints that do not need the database.

**Common mistakes:**
- "A process that can't reach its database isn't healthy" — this conflates *unable to
  serve* with *broken*. Restarting fixes the second, never the first.
- Forgetting the recovery phase: every instance cold-starts at once and opens its
  full pool simultaneously, hitting Postgres with a thundering herd right when it is
  most fragile.

**Related questions:** Should `/readyz` also fail when MinIO is down, given uploads
need it but reads do not? What is the argument for a readiness check that degrades
per-dependency rather than a single boolean?

**Session record:**
- *Question asked:* A teammate points the liveness probe at the same check `/readyz` uses ("a process that can't reach the database isn't healthy"). Postgres then fails over for 40 seconds. What happens to the fleet, and why is that worse than no liveness probe at all?
- *Answer given:* "Every API instance fails its liveness probe. Kubernetes/orchestrator assumes all API processes are dead and restarts the entire API fleet simultaneously. The restarting containers immediately fail liveness again because Postgres is still failing over. The fleet enters a CrashLoopBackOff stampede. When Postgres comes back up, all API instances cold-start at once, overwhelming DB connection pools and extending the outage far past 40 seconds."
- *Grade:* Pass, strong — including the second-order thundering-herd effect on recovery, which most candidates miss. Worth adding for sharpness: CrashLoopBackOff's backoff is *exponential*, so instances can still be waiting out a backoff window after Postgres is healthy — that is the cleanest statement of "worse than no probe." Also that a restart destroys in-flight work, which a readiness failure does not.

---

## 3. Why `readyz` is `def` and not `async def`

**Where it appears:** `src/app/api/routes/health.py` — the comment above `def readyz`.
It is the concrete consequence of this week's locked decision: sync SQLAlchemy
everywhere, `def` endpoints running in FastAPI's threadpool.

**Interview answer (say this out loud):**
FastAPI runs `async def` handlers directly on the event loop and `def` handlers in a
threadpool. `check_database_connection` makes a blocking driver call, so inside an
`async def` it blocks the loop for the full duration — 5 seconds when Postgres is
unreachable. Everything on that loop stalls, and that is broader than it first looks:
not just other `async` handlers, but *every* request the process is handling,
including the `def` endpoints running in threadpool threads, because their responses
still have to be written back through the event loop. `/healthz`, which touches
nothing, would stop answering. And since probes arrive every 5s while each blocks for
5s, the loop would be blocked essentially permanently — a process that looks alive
and serves nothing. The one-word change from `def` to `async def` is one of the most
expensive edits available in a FastAPI codebase.

**Common mistakes:**
- Believing threadpool endpoints are insulated from a blocked loop. They are
  insulated while *executing*, not while being scheduled or replying.
- Assuming `async def` is the faster default. It is faster only for genuinely
  non-blocking work; wrapping blocking calls in it is strictly worse than `def`.

**Related questions:** If you had to keep `async def`, what are the two ways to make
the blocking call safe, and what does each cost? Which of our current dependencies
would stall the loop the same way (pandas profiling, the Docker SDK)?

**Session record:**
- *Question asked:* Someone changes `def readyz` to `async def` and nothing else. Postgres is unreachable so each check takes the full 5s. What happens to the other requests in flight — specifically which ones suffer, and why?
- *Answer given:* "FastAPI executes async def endpoints directly on the single-threaded asyncio event loop. Calling synchronous check_database_connection() blocks the main thread for 5 seconds. ALL concurrent requests on that worker process suffer, including non-database endpoints (/healthz, static routes, WebSocket pings). The event loop cannot process I/O or switch tasks for any request during those 5 seconds."
- *Grade:* Pass. Correct mechanism and correct blast radius. The one nuance worth adding: spell out *why* even threadpool-executed `def` endpoints stall — they execute off-loop, but their responses are still written back through the blocked loop, so "everything on this process" is right for a reason beyond "it's all one loop."
