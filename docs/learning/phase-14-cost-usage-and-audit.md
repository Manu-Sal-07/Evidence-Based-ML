# Phase 14 — cost, usage, and the audit trail

Quiz taken 2026-09-28. Three questions on week 14, two spaced-repetition
(week 8 leases, week 3 storage ordering). Overall: strong. Every answer landed
the core idea; the misses were in *mechanism* (how a lease is really lost) and
in one fact the code itself had wrong — Q5 surfaced a component that was
documented as existing and never built.

---

## 1. A ledger is deliberately not idempotent

**Question.** `agent_runs` has no unique constraint on `(investigation_id,
node)`. A worker's lease is reaped mid-`generate_plans` and the job is
redelivered. What ends up in `agent_runs`, and why is that right when
`executions` does the opposite?

**Sri's answer (summary).** Two rows: worker 1's scope writes its row in an
independent transaction before its `jobs.complete()` is refused as
`LEASE_LOST`; worker 2 writes its own. Correct because `agent_runs` is an
accounting ledger — the provider really served two requests — while
`executions` is domain state guarded by `idempotency_key = "execute:{plan_version_id}"`
because a second execution means a second training run and duplicate evidence.

**Grade: right.** Two corrections of detail:

- **How the lease is lost.** The answer said the heartbeat "pauses while the
  LLM is responding". It does not: the heartbeat is a separate thread
  (`worker/heartbeat.py`), and an LLM call is network I/O, which releases the
  GIL — the heartbeat keeps extending the lease the whole time. A lease is lost
  when the *whole process* stops being scheduled (a stop-the-world GC pause, a
  VM migration, a laptop lid) or when the heartbeat cannot reach Postgres.
  That distinction matters in an interview: "a slow call loses the lease"
  would mean the lease is too short; "a frozen process loses the lease" is the
  case leases exist for.
- The recorder is `agents/composition.py::agent_run_recorder`, not
  `write_agent_run`.

**Concept.** Idempotency protects *effects* from duplicate delivery. A record
*of* effects must do the opposite: every attempt that cost something gets a row.

**Where.** `agents/metering.py::agent_run_scope` (own transaction, in the
`finally`); `domain/entities.py::AgentRun` docstring; contrast
`executions.idempotency_key` (week 8).

**Interview answer.** "Our queue is at-least-once, so most tables are made
idempotent — a redelivered job hits a unique constraint and changes nothing.
`agent_runs` is the exception because it's a cost ledger: if a job is
redelivered, the model really was called twice and really was paid twice.
Deduplicating would under-report cost on exactly the runs that went wrong. So
effects are idempotent, and the record of what was spent is append-only."

**Common mistakes.** Adding `ON CONFLICT DO NOTHING` to a ledger "for
consistency"; writing the ledger row inside the node's own transaction, so a
rollback erases the cost of the failed run.

**Related.** Week 8 Q2 (leases are not locks); Q4 below.

---

## 2. Never let bookkeeping mask the real exception

**Question.** A node raises, then `record()` in the `finally` also raises
because Postgres is down. What does the caller see, and why does `_write`
treat the ERROR and OK paths differently?

**Sri's answer (summary).** The caller sees the node's original exception. An
exception raised in a `finally` replaces the one in flight, so on the ERROR
path `_write` logs and swallows; on the OK path there is nothing to mask, so
it raises — which is what lets `agent_runs_deterministic_has_no_tokens` fail
loudly. Making both raise destroys the root cause and misclassifies retries;
making both swallow silences the constraint.

**Grade: right, and the "what would break both ways" half was complete.** One
layer missing:

- In production, "Postgres is down" never reaches `_write` at all.
  `agent_run_recorder` catches `OperationalError` itself and drops the row with
  a logged error — on **both** paths — because raising would fail the job, the
  queue would redeliver it, and the node would run and *pay again* just to
  replace a row recording what it paid. `_write`'s guard is the second layer,
  for whatever else escapes the recorder (an `IntegrityError` during an
  already-failing step). Two layers, two different reasons.
- Small correction: `PlannerRejectedError` never reaches the scope. The node
  catches it and records a FAILED state delta, so the row is `FAILED` with
  `error = "PLANNER_REJECTED"`, not `ERROR`.

**Interview answer.** "A `raise` inside `finally` replaces the exception in
flight, so if the audit write fails while the step is already failing, you
lose the real error and get a database error instead. We swallow recording
failures on the error path and raise them on the success path, where a
failure means a constraint caught a bug. And connection failures are dropped
at the recorder, because failing the job to save a cost row would re-run —
and re-pay for — the thing being costed."

**Common mistakes.** A bare `raise` in cleanup code; `except Exception: pass`
everywhere, which hides the constraint violations you added on purpose.

**Related.** Week 8's "retry infrastructure, never retry input".

---

## 3. Why a denial is audited in the service, not the exception handler

**Question.** Why commit the DENIED row before raising, instead of writing it
in the API exception handler when a 404 comes back?

**Sri's answer (summary).** (1) `deny()` rolls back first, so nothing
half-staged commits alongside the denial; an exception handler would have to
commit the session, and `get_session` rolls back anyway. (2) Only
state-changing denials are audited, and only the service knows the action and
whether the id was foreign or missing; the handler sees one generic 404.

**Grade: right on both, plus a third point (`get_session`'s rollback) I did
not ask for.** One nuance: in every current call site the ownership check runs
*before* anything is staged, so the rollback is defensive rather than
load-bearing today — it becomes load-bearing the first time someone adds a
check mid-method.

**Concept.** Success and denial have opposite transaction needs. Success must
commit *with* the change; a denial must commit *without* anything else.

**Where.** `application/audit.py` (`record` vs `deny`);
`PlanService._authorized_version_and_plan` and `_deny`;
`DatasetService._owned_dataset`.

**Interview answer.** "Success rows are written in the same transaction as the
change, so an action and its record are one fact — no crash window between
them. Denials are the opposite: the request is failing, so we roll back
whatever it staged, commit the denial on its own, then raise. That has to
happen in the service, because only the service knows which action was
refused and whether the id existed — the client gets an identical 404 either
way, so it can't be used to enumerate."

**Common mistakes.** Auditing after the commit at the API edge (a crash loses
the record); auditing every 404 including reads (noise buries the real
refusals); putting the foreign/missing distinction in the response.

**Related.** Week 3's outbox; week 2's refresh-token reuse, which already
committed before raising.

---

## 4. (Week 8) The stale completion

**Question.** A worker pauses 40s, the reaper requeues, a second worker
claims the job. The first wakes and tries to complete. What stops it?

**Sri's answer.** The owner guard in `SqlAlchemyJobRepository.complete`:
`AND locked_by = :owner` (plus the status check) matches zero rows once
worker 2 holds the job; `complete` returns `False` and the outcome is
`LEASE_LOST`. Quoted the SQL exactly.

**Grade: right, including the exact SQL.** Worth adding: the guard only stops
the *status* write. Anything worker 1 already did (called the LLM, trained a
model) was not undone by it — that is made harmless by the consumer's
idempotency key, which is the other half of "at-least-once plus idempotent
consumers" (the `complete()` docstring says exactly this).

---

## 5. (Week 3) Object written, commit fails — and a sweeper that does not exist

**Question.** MinIO write succeeds, then the transaction holding the dataset,
version, job and audit rows fails to commit. What's left, is it safe, what
cleans it up?

**Sri's answer (summary).** Postgres: nothing — all four rows roll back
together. MinIO: an orphan at a key made entirely of server-minted UUIDs,
which no client or worker can discover, so it is safe; the reverse order
would leave a row pointing at missing bytes, which nothing can repair.
Cleanup: a reconciliation job that lists objects, compares against
`dataset_versions.storage_uri`, and deletes unreferenced objects older than a
safety window.

**Grade: the first two parts are right. The third describes a component that
does not exist.** That is not your mistake — the code said it did.
`application/datasets.py` claimed orphans are what "the reconciliation job
already sweeps", and `object_store.py` said the same. ADR-007 *describes* the
job; `grep` finds no implementation anywhere in `src/` or `scripts/`. Orphans
are safe, and they accumulate forever.

This is the same shape as week 12.5's leakage gap: a design document and a
code comment agreed with each other, and neither was checked against the
code. Fixed today at the level of honesty — the comments now say it is not
built, and `01 roadmap.md` §1 lists it as a verified gap. Building it is a
separate decision, because it deletes data.

Your design for it is the right one, and the safety window is the part people
miss: without it, the sweeper can list an object in the gap between an
upload's `put_stream` and its commit, find no row, and delete a file whose row
is about to exist — turning a harmless orphan into the one unrepairable state
(a row with no bytes).

**Interview answer.** "We write the object first, then the row. If the commit
fails, we leave an orphan, which is safe: its key is made of UUIDs we
generated, so nothing can ever reference it. The opposite order can leave a
row pointing at bytes that don't exist, which no process can fix. Orphans are
collected by a reconciliation sweep that deletes unreferenced objects older
than a safety window — the window is what stops it racing an in-flight
upload."

**Common mistakes.** Deleting the object in an `except` after a failed commit
(a crash skips the `except`; the sweeper is still needed); a sweeper with no
age threshold.

---

## What changed in the repo because of this quiz

- Corrected three comments claiming the sweeper exists
  (`application/datasets.py`, `infrastructure/storage/object_store.py`).
- `01 roadmap.md` §1: the orphaned-object sweeper added as a verified gap.
