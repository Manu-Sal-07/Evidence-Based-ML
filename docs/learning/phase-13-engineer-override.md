# Phase 13 — Engineer Override: human-initiated plan revision

Revision notes compiled 2026-09-24, from a live quiz — Sri had not seen these
questions before answering, unlike phases 8-11's some pre-written sessions.
Every claim below was checked against the code on disk before grading, not
assumed correct on the strength of how it read. Format per `CLAUDE.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related
questions, plus a Session record per question.

**The headline result of this session: question 4 surfaced a real, previously
unknown race condition in code written earlier the same day, and the fix
below is now in `src/app/application/plans.py` with a regression test.**
This is not a hypothetical for the notes — it is the system working as
`CLAUDE.md` §4.2 intends: a hard question, checked against the actual code
rather than trusted on its own authority, found something a spec-writing
pass had missed.

---

## 1. Why the revision endpoint enqueues a job instead of calling the LLM

**Concept.** Expensive, LLM-bound work must never run inside an HTTP request
— `CLAUDE.md` §6 — so `POST /plans/{id}/revise` can only ever do cheap,
synchronous checks and hand the actual work to a job.

**Where it appears.** `src/app/api/dependencies/auth.py::get_plan_service`
constructs `PlanService` with `planner=None`; `PlanService.request_revision`
in `src/app/application/plans.py` does the ownership/status/baseline/budget
checks and enqueues `revise_plan_job`.

**Interview answer.** "It's not just convention — it's structurally
impossible for this endpoint to call an LLM. `get_plan_service` wires the
HTTP-facing `PlanService` with `planner=None`, so `request_revision` has no
planner to call even if someone tried. Generating a revision needs a full
profile lookup, an LLM round trip with up to one reprompt, and schema
validation — tens of seconds, during which a synchronous `def` endpoint
would pin one of FastAPI's threadpool threads and one of the ten database
connections for the whole span. That's exactly the failure mode week 12's
load test found at 250 concurrent users: the ten-connection pool exhausts
long before the forty-thread pool does. So `request_revision` does its
checks in low-single-digit milliseconds, enqueues one row, commits, and
returns 202 with a job id."

**Common mistakes.** None — this answer correctly named the *structural*
enforcement (`planner=None`) rather than just citing the rule in prose, which
is the stronger version of this answer.

**Session record:**
- *Question asked:* "Why does `POST /plans/{id}/revise` enqueue a job instead
  of calling `generate_revision` directly inside the request, and which rule
  in this repo forces that?"
- *Answer given:* Correctly identified `CLAUDE.md` §6, traced the
  architectural enforcement to `get_plan_service`'s `planner=None`, and
  connected it to the week-12 load test's actual measured bottleneck (DB
  pool before threadpool) rather than a generic "it would be slow."
- *Grade:* Pass, no corrections.

---

## 2. What state a plan version is in after a mid-write `SIGKILL`

**Concept.** A multi-statement write inside one uncommitted transaction is
all-or-nothing: a crash before `commit()` leaves the database exactly as it
was, because Postgres rolls back whatever the dying connection never
committed.

**Where it appears.** `PlanService.apply_human_revision` — `generate_revision`
succeeds, then `supersede_version()` and `add_version()` both execute against
the open session, and only the trailing `self._uow.commit()` makes either
durable.

**Interview answer.** "Nothing changes. `supersede_version` and `add_version`
are just statements queued against an open SQLAlchemy session — Postgres
hasn't durably applied either one until the transaction commits. A `SIGKILL`
closes the socket; Postgres notices the dead connection and rolls back
whatever was in flight. So the row is still `PROPOSED`, exactly as it was
before this attempt started. On redelivery, `apply_human_revision` reads the
version, sees `status == 'PROPOSED'`, and runs the whole thing again from
scratch — the earlier attempt left no trace to clean up or reconcile."

**Common mistakes.** None. The answer correctly distinguished this from the
"already-succeeded, now redelivered" case (`test_a_second_call_after_success_is_a_no_op`)
by explaining *why* this particular crash point produces a clean restart
rather than a no-op — a distinction it would have been easy to blur.

**Session record:**
- *Question asked:* "Say the worker is running `apply_human_revision`:
  `generate_revision` succeeds, `supersede_version(...)` runs, and then the
  process is `SIGKILL`ed before `self._uow.commit()`. When the job is
  redelivered, what state is the plan version actually in, and what does
  `apply_human_revision` do about it?"
- *Answer given:* Version stays `PROPOSED`; Postgres auto-rollback on
  connection loss; redelivery re-runs the whole revision cleanly.
- *Grade:* Pass, no corrections.

---

## 3. Why revision is restricted to candidates, never the baseline

**Concept.** `ExecutionService._find_baseline` resolves "the baseline" by
scanning every non-`REJECTED` version of every plan for one with
`is_baseline=True` — including a `SUPERSEDED` one. Revising the baseline
would silently resurrect the one being replaced.

**Where it appears.** `application/execution.py::ExecutionService._find_baseline`;
the restriction itself in `PlanService.request_revision`'s baseline check.

**Interview answer.** "Every revision path in this codebase — the Skeptic's
automatic one and this one — is required to produce a non-baseline plan.
If a human revised the baseline, v1 (the original baseline) goes
`SUPERSEDED` and v2 (`is_baseline=False`) goes `PROPOSED`. The next time
something is approved, `_find_baseline` walks every version of every plan
looking for `is_baseline=True` among anything that isn't `REJECTED` —
`SUPERSEDED` doesn't disqualify a row. It skips v2 (not a baseline), finds
v1, and returns it: the exact plan the human just replaced, silently reused
as the floor every candidate is measured against. The only sound fix is to
reject the baseline and start a new investigation with a different problem
spec, not edit the yardstick mid-investigation."

**Common mistakes.** None. Correctly cited the exact code path rather than
asserting the restriction as a bare rule, and independently arrived at the
same "reject and re-open" conclusion the endpoint's own error message gives.

**Session record:**
- *Question asked:* "Why is a human's revision restricted to non-baseline
  candidates only — what would concretely go wrong if the endpoint let
  someone revise the baseline plan?"
- *Answer given:* Traced `_find_baseline`'s scan precisely, including that
  `SUPERSEDED` doesn't disqualify a row, and named the resurrection failure
  mode exactly.
- *Grade:* Pass, no corrections.

---

## 4. A stalled worker's lease is reaped — what stops it writing anyway

**Concept.** Two independent guards apply here, and they protect different
things. `jobs.complete()`'s ownership check protects the **job row** — it
correctly stops a stale worker from stamping a job `COMPLETED` out from under
whoever now owns it. It does **not**, by itself, stop that same stale worker
from writing to an unrelated table (`plan_versions`) using data it computed
before it lost the lease. That second guard has to exist separately, on the
write itself — and until this session, it did not.

**Where it appears.** The job-layer guard:
`SqlAlchemyJobRepository.complete()` in `infrastructure/db/repositories.py`
— `UPDATE jobs SET status='COMPLETED' ... WHERE id=:id AND (owner IS NULL OR
locked_by=:owner) AND status IN ('RUNNING','CANCEL_REQUESTED')`, returning
`False` (surfaced as `JobOutcome(action="LEASE_LOST")` in
`application/jobs.py`) when the row no longer belongs to the caller. The
write-layer guard, **added this session**:
`PlanService.apply_human_revision` now re-reads the plan version's status
immediately before writing, not only once at the top of the method.

**The gap, precisely.** Before this session, `apply_human_revision` checked
`version.status == 'PROPOSED'` once, *before* calling `generate_revision` —
the slow step (an LLM round trip, up to one reprompt). If that call took
long enough for this worker's lease to be reaped and the same job
redelivered to and *finished* by a second worker, the first worker would
return from its LLM call holding a stale-but-unchecked belief that the
version was still `PROPOSED`. It would then:

1. Call `supersede_version(plan_version_id)` — a no-op, since that UPDATE is
   guarded by `WHERE status='PROPOSED'` and the second worker had already
   moved it to `SUPERSEDED`.
2. Call `next_version_number(plan_id)` — this is a **fresh** `SELECT
   max(version)` at write time, so it correctly returns `3`, not `2`. It does
   **not** collide with the second worker's already-inserted v2.
3. Call `add_version()` unconditionally — an unguarded `INSERT`, which
   succeeds.

The result: a second, superfluous `PROPOSED` v3 sitting alongside the
legitimate v2, both live proposals of the same plan lineage — a state
nothing downstream expects, and neither `plan_versions_plan_version_uniq`
(version numbers were never going to collide) nor
`investigations_human_revision_count_check` (the count would land on `2`,
which is a true count of two revision attempts and does not exceed the
budget) would have caught it.

**The fix.** `apply_human_revision` now re-fetches the version and re-checks
its status immediately before the write, after `generate_revision` returns —
catching exactly the case where another worker's entire commit happened
during this call. Regression test:
`tests/integration/test_human_revision.py::test_a_worker_that_finishes_late_does_not_duplicate_a_completed_revision`,
using a fake planner that mutates the row mid-call to stand in for the
second worker's commit.

**Interview answer.** "The job queue's ownership guard on `complete()` and
the domain guard on the plan write are two separate mechanisms protecting
two separate tables, and conflating them is the actual mistake to avoid
here. `complete()`'s `WHERE locked_by = :owner AND status IN (...)` correctly
stops a stale worker from marking the *job* done after its lease was stolen
— that part was already correct. But nothing forced the *plan write* itself
to notice the same staleness, because the status check happened once, before
the slow LLM call, not again right before the write. A worker whose lease
was reaped mid-call could still finish its LLM call, find its stale
in-memory belief unchallenged, and insert a second `PROPOSED` version next
to the one another worker had already written — no unique constraint stops
it, because the version number is computed fresh at write time specifically
so legitimate sequential revisions don't collide. The fix is a second,
cheap status check immediately before the write."

**Common mistakes — this is where the answer needed correcting.** The
job-queue half (`complete()`'s ownership guard, `LEASE_LOST`, the exact SQL)
was reproduced with real precision — clearly read from the actual code, not
inferred. The storage-layer half was wrong: it named
`plan_versions_plan_version_uniq` and `investigations_human_revision_count_check`
as the backstop that would prevent a duplicate write, reasoning from "there
must be a constraint for this" rather than tracing what `next_version_number`
and the increment actually compute at write time. Neither constraint fires
in this race, which is exactly why it was a real, live gap rather than a
theoretical one already covered by the schema. The general lesson: a CHECK
constraint only refuses a state its own condition can see: `<= 2` cannot
object to a state that is honestly `2` because two revisions genuinely
happened, even though one of them was redundant, and a UNIQUE constraint
cannot object to a value nothing forced to collide.

**Related questions.** Now that the re-check exists, is the write actually
safe under true concurrency (two workers running the *same* delivery of a
job at once), or does it only close the redelivery-after-reap case? (Answer:
`FOR UPDATE SKIP LOCKED`'s job-claim step already guarantees at most one
worker is ever executing a given job delivery at a time; the scenario this
guards against is strictly sequential deliveries of the same logical job,
one of which is simply slow. Two truly simultaneous writers to the same
`plan_versions` row would need the re-check itself to be atomic with the
write — e.g. an UPDATE-guarded write, the same pattern `supersede_version`
already uses — which the fresh SELECT-then-write here is not, and would be
the next thing to tighten if that assumption ever stopped holding.)

**Session record:**
- *Question asked:* "A worker claims a `revise_plan` job; its heartbeat
  thread stalls past the lease timeout while the LLM call is still in
  flight, and the reaper reclaims the job. The stalled worker's LLM call then
  returns, and it tries to write the new plan version. What actually stops
  it, mechanically?"
- *Answer given:* Job-queue ownership guard on `complete()`: fully correct,
  precise SQL reproduced. Storage-layer guard: incorrect — named constraints
  that do not fire in this race.
- *Grade:* Partial. The half of the answer that mattered most for the queue
  mechanics was exactly right. The half about what protects the actual data
  write was wrong, and tracing *why* it was wrong found a genuine bug, now
  fixed (`application/plans.py::apply_human_revision`) and tested.

---

## 5. Blast radius of a missing `revoke_family` call

**Concept.** Refresh-token rotation with reuse detection has exactly one job:
turn "this token was used twice" into "burn the whole chain." Skip the burn
and the *detection* still fires (the victim is correctly rejected) but the
*response* to it — the only part that actually protects anyone — never
happens.

**Where it appears.** `application/auth.py::AuthService.refresh` — the
`stored.used_at is not None` branch. `login()` mints a fresh `family_id` per
login; `refresh()` reuses `stored.family_id` when rotating, so a family
tracks one continuous session across its rotations.

**Interview answer.** "The reuse check still fires — that part doesn't
depend on `revoke_family` at all, it's the `used_at is not None` condition
above it. What's missing is the *consequence*. Walk the timeline: attacker
steals R1 and refreshes first — that's not reuse, it's R1's first use, so it
rotates normally and the attacker gets R2 in the same family. Later the
victim tries to use R1 — now genuinely a replay, since `used_at` is set —
and gets rejected. Without `revoke_family`, that rejection is the *only*
effect: R2 is never touched, so the attacker can keep rotating R2 → R3 → R4
indefinitely, fully authenticated, while the victim is locked out and has no
way to know why beyond 'my session expired.' Other logins are unaffected
because each one mints its own `family_id` — this is a single-session
compromise, not an account-wide one, but for that one session the alarm
fires and disarms itself in the same breath."

**Common mistakes.** None. Correctly separated "detection" from "response" —
the most common way to get this topic wrong is assuming the 401 the victim
sees means the attacker was also stopped, when in fact the two are
independent effects of the same branch, exactly as phase 2's original
session already established for the commit-ordering version of this
question.

**Session record:**
- *Question asked:* "Suppose `AuthService.refresh`'s reuse-detection branch
  raised `AuthenticationError` immediately without calling `revoke_family` at
  all — not just a commit-ordering issue, the call itself is missing. What's
  the actual blast radius: which other sessions, if any, stay silently usable
  afterward?"
- *Answer given:* Correct, complete timeline; correctly scoped the blast
  radius to the one compromised family via `login()`'s fresh `family_id`.
- *Grade:* Pass, no corrections.

---

## Summary

4 of 5 clean; question 4 was genuinely hard by design (a two-layer guard
where only the top layer is visible from reading `jobs.py` alone) and it
earned its keep: the wrong half of the answer is the reason
`apply_human_revision` has an extra status check today that it didn't have
this morning.
