# Phase 8 — The job queue, leases, and worker recovery

Revision notes compiled 2026-09-15, from a session where Sri worked out five deep
interview-style scenarios on his own (cross-validation leakage, sandbox isolation, worker
kill recovery, checkpoint schema evolution, and Redis rate limiting) and had them checked
against the code before turning them into spoken answers. This file and phase 9 pull out
the two that map to their build weeks. Format per `CLAUDE.md` §11: Concept → Where it
appears → Interview answer → Common mistakes → Related questions.

Unlike phases 0–7, this was not a live quiz graded against unseen questions — Sri wrote
the answers first. They were verified line-by-line against the code rather than assumed
correct, and every factual claim below (thresholds, defaults, function names) is
grounded in what is actually on disk. The corrections are noted inline rather than in a
separate scorecard, because there were few: the mechanism was right in every case, and
what verification added was precision — exact defaults, the reasoning already written
into the code's own comments, and one related mechanism (the "every worker reaps"
design) that hadn't come up in the original answer.

---

## 1. Claiming work without a broker: `FOR UPDATE SKIP LOCKED`

**Concept.** Multiple workers need to pull distinct jobs off a shared table without two
of them ever claiming the same row, and without a separate coordination service.

**Where it appears.** `src/app/infrastructure/db/repositories.py::claim()`, called from
`src/app/worker/loop.py`. ADR-004 rules out a message broker (Redis, RabbitMQ, Celery)
for this specifically: Postgres is already the system of record, and `SKIP LOCKED` gives
safe concurrent claiming as a plain query rather than a second piece of infrastructure
that can itself be down.

**Interview answer.** "Each worker runs a `SELECT ... FOR UPDATE SKIP LOCKED` that locks
and returns one unclaimed row, skipping any row another worker already has locked. The
database's own row locks are the coordination — nothing external has to track which
worker owns which job. It's scoped down from a broker on purpose: this system already
treats Postgres as the single source of truth, and a second queue technology would be a
second thing that can drift from it or go down independently."

**Common mistakes.**
- Assuming any concurrent job queue needs a dedicated broker. `SKIP LOCKED` is
  specifically Postgres's answer to "give me one row nobody else has, and don't make me
  wait for a row someone else is using."
- Confusing this with optimistic concurrency (retry on conflict). This is pessimistic —
  the row is genuinely locked for the claiming transaction, not just version-checked.

**Related questions.** What would change if two workers ran on two different database
replicas? (Answer: this pattern needs a single writer; it does not extend to
multi-primary without a different design.)

---

## 2. Leases are not locks — heartbeats, the reaper, and what a hard kill actually leaks

**Concept.** A lock is held by a database connection and dies with it — invisible to
everyone else, and useless to a reaper, because from outside "the worker is busy" and
"the worker is gone" look identical. A **lease** is a plain timestamp column instead:
anyone can read it, and "`lease_expires_at` is in the past" is a fact any other worker's
query can act on.

**Where it appears.** `src/app/domain/jobs.py` (the `LeaseState` enum and its docstring
spell out the lock-vs-lease distinction explicitly). Defaults:
`job_lease_seconds = 90`, `job_heartbeat_interval_seconds = 30`
(`src/app/config.py`), with a validator that requires the heartbeat interval to be less
than half the lease, so a single missed beat can't expire it. Recovery is
`SqlAlchemyJobRepository.reap_expired_leases()` (`infrastructure/db/repositories.py:1067`),
called from `application/jobs.py::reap_expired_leases()`.

**The timeline — worker hard-killed mid-training.**

```
t0    worker-1 claims the job; lease_expires_at = now + 90s
t0+   heartbeat thread renews the lease every 30s while training runs
t=90  `kill -9 worker-1`. The heartbeat thread dies instantly with the process —
      no graceful shutdown, so the `finally: container.remove(force=True)` in
      the sandbox launcher never runs. The Docker container keeps running on the
      host daemon, orphaned; the host staging directory
      (`tempfile.TemporaryDirectory`) is never cleaned up either.
t=90..180  the lease is no longer being renewed. jobs row still shows
      status='RUNNING', locked_by='worker-1' — nothing has touched it yet.
t=~lease expiry   the next worker to poll runs `reap_expired_leases()` — every
      worker calls this periodically, not one elected leader (see below) —
      and its `WHERE lease_expires_at < now()` matches. The job resets to
      status='QUEUED', locked_by=NULL, lease_expires_at=NULL, attempts
      unchanged (attempts is bumped at claim, not here).
t=next claim   worker-2 claims it. `attempts` increments now.
```

**Why every worker reaps, not one leader.** The repository docstring makes the reasoning
explicit: leader election for a periodic, idempotent `UPDATE` would be a distributed
systems problem invented to avoid a cheap query. Two workers reaping at the same instant
is not a race — the second one's `WHERE lease_expires_at < now()` simply matches zero
rows, because the first one already cleared it.

**What actually happens on resume, and why it's safe.** The experiment/execution side
(week 9's `execute()`) checks `get_by_execution_and_plan()` before doing any work; it
returns `None` for worker-2 because the whole execution is committed in a single
transaction at the very end, and the OS closing worker-1's dead connection made Postgres
roll back everything uncommitted. So worker-2 doesn't resume a half-written execution —
it starts clean. What the queue's reaper does **not** clean up is the orphaned container
and the leaked staging directory; that's a real gap, covered in phase 9's notes, because
it's a sandbox-lifecycle problem rather than a queue one.

**Interview answer.** "A lease is a timestamp, not a lock, specifically so a reaper can
act on it from outside — a lock dies invisibly with the connection that held it, but
`lease_expires_at < now()` is a fact any worker's query can see and recover from. Every
worker runs the reap query on its own schedule rather than one elected leader doing it,
because leader election for an idempotent `UPDATE` is solving a distributed-systems
problem that doesn't exist here — two workers reaping the same expired job at once just
means the second query matches nothing."

**Common mistakes.**
- Trying to detect "the worker crashed" directly. The system never tries — it only ever
  asks "has this lease expired," which needs no signal from the dead process at all.
- Assuming `attempts` increments on failure. It increments at claim time specifically so
  a job that keeps hard-killing its worker (a "poison" job) still burns through its
  retry budget and goes `DEAD` instead of being reaped and reclaimed forever.
- Treating "the reaper ran" as proof the worker actually crashed. It only proves the
  lease wasn't renewed in time — a worker that's merely slow (GC pause, a long fold)
  looks identical until `LeaseState.LOST` tells it to stop, which is why the heartbeat
  reports back rather than firing and forgetting.

**Related questions.** What stops a worker from continuing to write results after its
lease has already been reaped and reassigned? (Answer: the heartbeat call itself returns
`LeaseState.LOST` when it finds the lease no longer belongs to it, and the job's own
handler is expected to check that and stop — a lease that can be stolen is only safe if
the loser actually notices.)

---

## 3. What gets retried: "retry infrastructure, never retry input"

**Concept.** Not every failure deserves a retry. Waiting doesn't fix a dataset version
that doesn't exist; it does often fix a database hiccup.

**Where it appears.** `classify_failure()` in `src/app/domain/jobs.py`. `AppError`
subclasses split two ways: `ServiceUnavailableError` — "a dependency is down" — retries.
The other typed domain errors (`NotFoundError`, `InvalidInputError`, `ConflictError`,
`AuthorizationError`) go straight to `DEAD`, because no amount of waiting changes a bad
input. Anything that *isn't* a typed `AppError` at all — an unexpected exception, a
driver error, a killed process — is treated as transient and retried.

**The case that's easy to miss.** A handler that runs to completion and records a
*domain* conclusion — the planner produced nothing valid, or the graph parked the
investigation waiting on the LLM — never reaches `classify_failure` at all, because it
didn't raise. The job is `COMPLETED`. Retrying it would mean paying for the same LLM
calls again to reach the same documented conclusion.

**Interview answer.** "The rule is retry infrastructure, never retry input. A
`ServiceUnavailableError` retries because the thing that failed is probably still there
and just needs time; a `NotFoundError` goes dead immediately because retrying it can
never succeed and burning the retry budget just delays the operator finding out. A
handler that reaches a real conclusion — even a negative one — isn't a failure at all
from the queue's point of view; it completes normally, because re-running it would
re-bill the same LLM calls for an answer that's already been recorded."

**Common mistakes.**
- Conflating "retryable" with "has retry budget left." Classification happens first:
  `resolve_failure()` checks *is this the kind of thing retrying fixes* before it ever
  checks *is there budget left* — a job with attempts remaining still goes `DEAD`
  immediately for a bad input, not RETRY.
- Assuming a domain failure and an infrastructure failure look different to the caller.
  They're distinguished entirely by exception type, which is why every layer that can
  fail has to raise the right typed error rather than a bare `Exception`.

**Related questions.** What happens if a handler raises a plain `Exception` because of an
actual bug rather than a transient fault? (It's retried like an infrastructure failure,
up to the attempt budget, then goes `DEAD` — which is a real cost of treating "unknown"
as "assume transient," but the alternative is a bug in error-typing silently discarding
work with no retry at all.)

---

## 4. Full jitter, and why the randomness is injected rather than global

**Concept.** Exponential backoff alone re-creates the outage it's trying to recover from:
if an LLM provider drops every in-flight job at once, a fixed schedule retries all of
them at the same instant, every round, forever.

**Where it appears.** `RetryPolicy` in `src/app/domain/jobs.py` — `delay_for()` draws a
uniform random multiplier over `[0, nominal_delay]` rather than using the nominal delay
directly, and takes its `rng` as a constructor parameter rather than calling
`random.random()` inline.

**Interview answer.** "Backoff has to be exponential because retrying a stressed
dependency at a constant interval just keeps the load on it constant while it's trying
to recover. But exponential alone still retries everyone in lockstep after a shared
outage — full jitter spreads that out by drawing the actual delay uniformly between zero
and the nominal backoff, at the cost of some jobs retrying sooner than the schedule
implies. The RNG is injected as a parameter specifically so the schedule is a pure,
testable function — with jitter turned off, the sequence is exactly 1s, 2s, 4s, and
that's what the test asserts."

**Common mistakes.**
- Treating jitter as a nice-to-have rather than the actual fix for the thundering-herd
  failure mode — exponential backoff without jitter doesn't solve the synchronized-retry
  problem, it just slows down how often it recurs.
- Testing a jittered schedule by asserting on `random.random()` output directly instead
  of injecting a fake RNG — which is exactly what this design avoids.

**Related questions.** Why is `max_seconds` capped rather than letting the exponential
grow unbounded? (Without it, attempt 12 of a long-lived job schedules itself weeks out
and a stuck-looking row is actually just obeying its own backoff.)
