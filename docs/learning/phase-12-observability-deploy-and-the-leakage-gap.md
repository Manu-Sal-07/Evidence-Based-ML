# Phase 12 — Observability, deploy, LLM adapters, load testing, and the leakage-wiring gap

Revision notes from the week-12/12.5 build session (2026-09-19 through 2026-09-23),
graded against five unseen questions. Format per `CLAUDE.md` §11: Concept → Where it
appears → Interview answer → Common mistakes → Related questions.

**Scorecard: 5 correct outright.** Two of the five (Q1, Q4) were verified against the
actual SQL rather than reasoned about in the abstract — the right instinct, and it
showed in the precision of the answers. One (Q5) got the right conclusion by a route
that only defends against the harder version of the interviewer's objection, not the
easier one they're more likely to actually raise.

---

## 1. Why the graph job is enqueued *before* leakage detection runs

**Concept.** `detect_leakage_handler` calls `jobs.enqueue(run_investigation_job(...))`
before `LeakageService.detect()` runs — the downstream step is queued before the
upstream step it depends on has produced anything. That reads as backwards until you
see which transaction actually commits it.

**Where it appears.** `worker/handlers.py::detect_leakage_handler`. Both the enqueue and
`detect()`'s writes (findings, deleted+re-added) run against `self._session`, the same
`Session` opened once at the top of the handler; `detect()`'s own `uow.commit()` is the
only commit in the function.

**Interview answer.** "The enqueue and the detection writes share one session and commit
together, so from any other worker's point of view they become visible atomically. A
job only becomes claimable through `SELECT ... FOR UPDATE SKIP LOCKED`, which only scans
committed rows — so a second worker cannot claim `run_investigation` a microsecond
before the findings it depends on exist; that state is simply never visible to it. The
alternative order — commit detection, then enqueue in a second transaction — creates a
real gap: if the process dies between those two commits, the findings are durable but
nothing will ever pick the investigation back up, and it's stranded permanently with no
job in the queue to retry. This is `hld.md` §4.4's outbox pattern, applied one level
deeper than the plan-approval case it was first built for."

**Sri's answer: correct**, and it independently reached the same failure mode
(*"stranded investigation"*) the design exists to prevent, plus the reverse race (a fast
worker claiming the graph job before detection's commit, if the transactions were split
the other way). What it didn't quite say explicitly: *why* "same transaction" translates
to "safe" isn't just MVCC visibility in general — it's specifically that the claim query
is a `SELECT ... FOR UPDATE SKIP LOCKED` against committed rows, which is the concrete
mechanism connecting "uncommitted" to "unclaimable." Worth having that one sentence
ready, because "same transaction, so it's fine" is the kind of answer that invites the
follow-up "why does that make it fine?"

**Common mistakes.** Assuming ordering within a function body means anything by itself
in a system with commits — what matters is which statements share a transaction, not
which line comes first. A reviewer who flags this ordering without checking whether
both writes share a session is pattern-matching on "downstream before upstream" without
checking whether it's actually a race.

**Related questions.** "What happens to a `run_investigation` job if the worker process
is killed between the `INSERT` and the commit?" (Nothing — the whole transaction rolls
back, including the enqueue; this is exactly the dual-write problem ADR-004 chose
Postgres-as-queue to avoid, and it's why the outbox *is* the queue rather than a second
system next to it.)

---

## 2. Why `test_golden_path.py` didn't catch leakage detection being unwired

**Concept.** A test that manually calls an internal service method as "setup" before
asserting on a downstream component tests the downstream component's logic, not the
system's wiring — and the distinction is invisible from the test's own pass/fail signal.

**Where it appears.** `tests/acceptance/test_golden_path.py` called
`LeakageService.detect()` directly, by hand, then asserted plan validation blocked a
leaking plan. It had done this since week 6. `LeakageService.detect()` had no caller
anywhere in `src/` until week 12.5's `detect_leakage_handler` — the golden-path test
passed the entire time, because it was never testing whether anything in production
would make that call.

**Interview answer.** "The test answered 'given that detection has already run, does
validation block a leaking plan' — which is a real and correct thing to test, and it
passed. What it never asked is 'does anything in the system actually cause detection to
run.' Those are different claims, and a test that manually assembles Component B's
output before testing Component C provides zero coverage of the trigger connecting A to
B. The fix isn't a better assertion in the same test — it's a separate test that drives
the *public entrypoint* (the API) and checks that the real dispatch mechanism (the job
queue) fires, which is what `test_leakage_wiring.py` does."

**Sri's answer: correct**, with the general rule stated precisely: "if Component A is
specified to trigger Component B, the test must invoke A through its production
entrypoint and assert B runs via the real dispatch mechanism" — that's the rule, not a
paraphrase of it.

**Common mistakes.** Treating "the test passed for three weeks" as evidence the feature
worked. A green test only proves what it actually exercises; it says nothing about what
it assumed as a precondition. The tell, in retrospect, was that `LeakageService.detect`
was called from test files and nowhere in `src/` — a grep any reviewer could have run.

**Related questions.** "You just shipped a wiring test for leakage detection. What's the
equivalent gap-shaped risk for the Skeptic and Decision nodes — is there a test proving
`resume_investigation` actually calls them, or only a test proving they compute the
right verdict given inputs?" (Worth checking — the pattern that bit leakage detection
is not unique to it.)

---

## 3. Reading a load-test collapse: why falling CPU under rising load means waiting, not working

**Concept.** Throughput and CPU time both *dropping* as concurrency rises — rather than
latency merely rising — is the signature of threads blocked in a queue, not threads
doing slow work. The direction of the CPU signal is what tells you which one it is.

**Where it appears.** `docs/deploy/load-test-results.md` §3: at 100 users, 72.8 RPS and
58.1s of measured CPU; at 250 users, 15.5 RPS and 18.9s of CPU, with 43.87% of requests
failing `sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 5 reached`.

**Interview answer.** "A compute-bound bottleneck saturates the CPU — it pegs near 100%
and stays there as load rises, because the CPU is genuinely the constraint. A
starvation bottleneck does the opposite: CPU time *falls* under rising load, because
threads are blocked off-CPU waiting on a resource — here, a connection pool capped at
ten. And because each request holds its connection for its full duration, contention
creates a feedback loop: waiting lengthens hold times, and longer hold times create more
waiting, which is why this collapses sharply between 100 and 250 users rather than
degrading smoothly."

**Sri's answer: correct**, and the feedback-loop mechanism — waiting extends hold time,
hold time extends waiting — is the harder half of this to articulate under pressure and
he got there unprompted. The connect-the-numbers reasoning (72.8→15.5 RPS *and*
58.1s→18.9s CPU, not latency alone) is exactly the right two signals to cite together;
either one alone is weaker evidence.

**Common mistakes.** Citing rising latency alone as evidence of "the bottleneck." Rising
latency is consistent with *either* a compute bottleneck or a waiting bottleneck — it's
the CPU trend, not the latency trend, that disambiguates them.

**Related questions.** "ADR-011 predicted the threadpool (40 threads) would be the
ceiling, not the connection pool (10 connections). Given that prediction was measured
and found wrong, what would you check *first* before touching either number — and why
is 'just raise both' the wrong first move even though it would probably help?" (Because
raising the pool size interacts with Postgres's shared `max_connections`, and you'd want
to know the actual query cost per request — two DB round trips per authenticated
request, one of them `get_current_user` — before deciding whether the fix is pool size,
query count, or something else; see Q5.)

---

## 4. At-least-once delivery on `detect_leakage`: what a racing second worker sees, and what stops duplication

**Concept.** Two mechanisms, not one, prevent a redelivered `detect_leakage` job from
producing duplicate state — and they protect two different things (the graph job row,
and the findings rows), which is why it takes two, not one.

**Where it appears.** `domain/jobs.py::detect_leakage_job` (idempotency key
`leakage:{investigation_id}`), `SqlAlchemyJobRepository.enqueue`'s
`ON CONFLICT (idempotency_key) WHERE status IN (...) DO NOTHING`, and
`LeakageService.detect`'s `delete_findings(..., detector=LEAKAGE_DETECTOR)` immediately
before `add_findings`.

**Interview answer.** "Under READ COMMITTED, the second worker's transaction sees
nothing the first worker's in-flight transaction has written — no findings, no job row —
until the first commits. Once it does commit, two separate guards apply to the second
worker's own attempt: the job side is protected by a partial unique index on
`idempotency_key`, scoped to non-terminal statuses, so its own `enqueue` call hits `ON
CONFLICT DO NOTHING` and becomes an inert no-op rather than a second graph job. The
findings side isn't protected by a constraint at all — it's protected by `detect()`
itself being idempotent: it deletes every existing finding scoped to
`detector='leakage'` before writing new ones, so a second full run converges on the same
state instead of appending duplicates. And if a lease got stolen mid-flight rather than
simply redelivered after completion, `complete()`'s `WHERE locked_by = :owner` guard
means the original worker's own completion write becomes a no-op too — it finds out via
a `False` return rather than silently overwriting a job a different worker now owns."

**Sri's answer: correct** on both primary mechanisms, and independently reached for
`complete()`'s ownership fencing as the third, adjacent piece — which the question
didn't explicitly ask for but is the right thing to bring up, since "redelivery" and
"lease theft" are two different races that both land on this handler. I checked the
exact SQL just now: `WHERE id = :id AND (CAST(:owner AS TEXT) IS NULL OR locked_by =
CAST(:owner AS TEXT)) AND status IN ('RUNNING', 'CANCEL_REQUESTED')` — matches what he
described.

**Common mistakes.** Assuming one mechanism ("idempotency key") covers everything a
handler writes. It only covers the job queue's own row; anything the handler writes to
*other* tables needs its own idempotency story, and "delete-then-insert scoped to this
detector" is `LeakageService`'s.

**Related questions.** "What would happen if `delete_findings` were scoped only to
`dataset_version_id` and not also to `detector='leakage'`?" (It would delete the
structural findings profiling wrote too — a leakage re-run would silently destroy week
4's output. `test_redelivery_replaces_findings_rather_than_duplicating_them` asserts
exactly this doesn't happen.)

---

## 5. `get_current_user`'s per-request DB lookup vs. a short-TTL cache

**Concept.** Week 2's choice to re-load identity from the database on every request,
rather than trust JWT claims, buys immediate revocation. A cache of any TTL — however
short — converts "immediate" into "within N seconds," which is a stated requirement
regressing, not an engineering inconvenience to be argued around.

**Where it appears.** `api/dependencies/auth.py::get_current_user`; `CLAUDE.md`'s
week-2 status line: *"identity is loaded from the database on every request... so
revocation is immediate."* Made newly relevant by `docs/deploy/load-test-results.md`
§3, where this lookup is one of the two DB round trips every authenticated request pays,
directly contributing to the pool pressure that collapsed at 250 users.

**Interview answer.** "This buys zero-window revocation — deactivate or delete a user
and the very next request fails, with no propagation delay to reason about. A cache
doesn't just add infrastructure cost; it silently redefines what 'revoked' means, from
'immediate' to 'eventually, within the TTL.' That's true even for the cheapest possible
cache — a 5-second in-process one with no Redis, no pub/sub, nothing distributed. The
argument against it isn't 'caching is complex,' it's 'this system already promised
immediate revocation, and any TTL breaks that promise by definition.' If the actual
requirement turns out to tolerate a few seconds of staleness, that's a legitimate reason
to revisit it — but it's a product conversation about what 'revoked' needs to mean, not
a free performance win."

**Sri's answer: right conclusion (keep the DB lookup), right primary trade-off
(immediate vs. windowed revocation), but the supporting argument reached for the wrong
version of the objection.** He argued against caching using multi-instance
distributed-cache problems — split-brain across containers, Redis pub/sub,
thundering-herd on expiry. Those are real costs of *a distributed cache specifically*,
but an interviewer proposing "just cache the user" is far more likely to mean a trivial
in-process TTL cache with no Redis at all — and split-brain-across-instances doesn't
apply to that at all; it's trivially consistent within a process, merely stale. The
argument that survives *that* version is narrower and doesn't need any infrastructure
premise: any TTL, even one second, means "revoked" no longer means "revoked right now,"
and that's a regression of a stated guarantee regardless of how the cache is
implemented. Lead with that sentence; the distributed-systems costs are a second,
weaker argument for if the first one doesn't land.

**Common mistakes.** Defending a design by listing implementation costs of the
alternative, when the stronger argument is that the alternative silently changes what
the system guarantees. Implementation costs invite a counter-offer ("what if we used a
simpler cache"); a broken guarantee doesn't.

**Related questions.** "Given the load test found the connection pool as the real
ceiling, and `get_current_user` is one of two DB round trips per authenticated request —
if you were told 'revocation must stay immediate, no exceptions,' what's a way to reduce
DB pressure *without* caching identity at all?" (Raising `db_pool_size`/`max_overflow`
is the cheap, already-recommended fix in the load-test report; a second real option is
collapsing the two round trips a request pays — identity load plus the endpoint's own
query — into one, if the endpoint's query can carry the ownership check itself rather
than trusting a separately-loaded user object.)
