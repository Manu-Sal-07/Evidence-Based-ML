# Phase 7 — The graph, the checkpointer, and the pause

Revision notes from the week-7 session (2026-09-13). Format per `CLAUDE.md` §11:
Concept → Where it appears in this project → Interview answer → Common mistakes →
Related questions.

---

## 1. Why graph state holds ids, not documents

**Concept.** A checkpoint is written on every super-step and may be deserialized days
later by code that has since been redeployed. Both facts push the same way: keep state
small, and keep it made of things whose meaning cannot change.

**Where it appears.** `src/app/agents/state.py` — `dataset_version_id` rather than the
profile, `plan_version_ids` rather than the plans. `extra="forbid"` and
`test_a_dataframe_cannot_be_put_into_state` enforce it.

**Interview answer.** "State carries ids and nodes re-fetch. The size argument is real —
a 1 MB profile would be rewritten on every super-step for data that is immutable and
already indexed — but the important one is versioning. A blob serialized three days ago
has to be deserialized by whatever code is deployed now, so a renamed field or a
tightened validator makes that checkpoint permanently unloadable and the investigation
unresumable. An id means the same thing forever."

**The distinction worth keeping.** Write amplification is a *performance* argument;
schema drift on resume is a *correctness* one. Lead with the second — it is the reason
the rule is absolute rather than a tuning choice.

**Common mistakes.**
- Reaching for "stale data" as the risk here. It is not: `dataset_versions` is immutable
  and `dataset_profiles` is UNIQUE per version, so a profile cannot change behind the
  checkpoint. Findings *can* change (week 5's detectors re-run), which is why state
  holds only the column names it needs and the graph re-derives the rest.
- Treating serializability as a framework quirk rather than as the property the pause
  depends on.

**Related questions.** Why is `revision_count` mirrored in state but authoritative only
in the database?

---

## 2. Two connection pools, and the self-deadlock one pool would cause

**Concept.** A unit of work that holds one connection while acquiring a second can
deadlock against itself once enough copies of it run concurrently. The pool size that
matters is not `max_size` but `max_size ÷ connections-held-per-unit-of-work`.

**Where it appears.** `src/app/infrastructure/langgraph/checkpointer.py` builds a
separate psycopg `ConnectionPool` instead of reusing the SQLAlchemy engine.

**The deadlock, traced.**

```
graph super-step begins
  checkpointer  checks out connection 1  ── held for the whole step
  node runs
    repository  asks for connection 2   ── pool is empty
                                            waits for a release
  the only thing that would release connection 1
  is the step completing, which needs the node
  to finish, which needs connection 2
```

At `pool_size=5 + max_overflow=5`, each graph run needs **two** connections, so this
deadlocks at roughly **five** concurrent runs, not ten. Dividing the pool by
connections-per-unit is the calculation people skip.

**Observable symptom.** The worker sits at 0% CPU with no log output — it is not
crashed, not looping, just waiting — until `pool_timeout` fires and the job dies with a
pool-exhaustion error. Silent stalls are the signature of this class of bug, and they
look nothing like the error they eventually produce.

**Interview answer.** "The checkpointer has its own small pool because the graph holds a
checkpointer connection for the duration of a super-step while the node inside that step
needs a repository session. On one shared pool that is a unit of work holding one
connection and waiting for a second, which self-deadlocks under concurrency. Two small
pools cannot. The cost is that the process now counts against `max_connections` three
ways rather than two."

**Common mistakes.**
- Comparing concurrency against `max_size` directly instead of against
  `max_size ÷ connections-per-request`.
- Assuming a deadlock announces itself. This one is indistinguishable from a slow
  database until the timeout.

**Related questions.** Which other operation in this codebase holds one resource while
acquiring another? (Upload: it streams to MinIO before opening the database transaction
— deliberately in that order, so the two are never held at once.)

---

## 3. Alembic owns the library's DDL — and what the seed does *not* do

**Concept.** A dependency that manages its own schema is a dependency that can change
your production database on a deploy nobody reviewed.

**Where it appears.** Migration `d3a71b8c05f2` copies `PostgresSaver.MIGRATIONS`;
`build_checkpointer(..., run_setup=False)` is the default;
`test_checkpointer_schema_has_not_drifted` fails if the copy goes stale.

**Interview answer.** "LangGraph will create its own four tables. We copy the DDL into a
migration instead, for three reasons: the schema stays exactly what Alembic says, the
application needs no `CREATE TABLE` privilege at runtime, and a library upgrade cannot
silently apply new DDL at process start. The duplication is a real cost, so a test
compares our copy against the installed library and fails the build when they diverge."

**Measured, and it corrects a wrong assumption.** The natural guess — mine in the first
draft of the migration docstring, and the one given in the loop — is that calling
`setup()` against an Alembic-built database would crash with "relation already exists".
**It does not.** Tested both ways this session:

```
seed present  → setup() succeeded
seed deleted  → setup() succeeded, and re-seeded checkpoint_migrations to (10 rows, max v=9)
```

Every statement in `PostgresSaver.MIGRATIONS` is guarded — `CREATE TABLE IF NOT EXISTS`,
`ADD COLUMN IF NOT EXISTS`, `CREATE INDEX ... IF NOT EXISTS` — so re-running all ten
steps is a harmless no-op.

So the `checkpoint_migrations` seed **avoids redundant DDL; it does not prevent a
failure.** What actually protects production is `run_setup=False`. The docstrings in
both the migration and `checkpointer.py` were corrected to say so.

**The general lesson.** "It would crash" is a plausible-sounding claim about someone
else's library that takes two minutes to check. Checking beat reasoning here, and the
corrected answer is *less* dramatic and more accurate — the risk is privileges and
unreviewed schema change, not an exception.

**Common mistakes.**
- Assuming re-running migrations must fail. Well-written migration DDL is idempotent.
- Copying a library's DDL without a drift test. The copy is the liability; the test is
  what makes the copy safe.

**Related questions.** What else in this repo is deliberately not allowed to create its
own infrastructure at boot? (`ensure_bucket()`, gated to `environment == "local"` in
week 3, for the same privilege argument.)

---

## 4. Crash mid-node, and what idempotency actually covers

**Concept.** LangGraph checkpoints at **super-step boundaries**, not statement by
statement. A node that dies halfway re-executes from its first line on resume.

**Where it appears.** `SqlAlchemyExecutionRepository.mark_running` uses
`func.coalesce(ExecutionRow.started_at, started_at)`;
`test_resuming_twice_does_not_rewrite_when_execution_started` pins it.

**The timeline.**

```
t0  approval commits: plan APPROVED, execution CREATED   (one transaction)
t1  worker A resumes; checkpoint says next = ('execute_plan',)
t2  execute_plan begins
t3  power loss. No checkpoint written — the super-step never completed.
--- lease expires, week 8's queue redelivers ---
t4  worker B resumes; checkpoint still says next = ('execute_plan',)
t5  execute_plan runs again, from line 1
t6  mark_running: status='RUNNING', started_at = coalesce(existing, now)
                                                 └── keeps worker A's timestamp
```

**Interview answer.** "Resume finds the checkpoint unchanged, because the crashed
super-step never committed one — so the node runs again from the top. Only the write is
idempotent: `started_at` uses `coalesce`, so a redelivery records nothing new rather than
moving the clock. The *graph* is not idempotent, and that distinction is the important
one."

**The part that matters for week 9.** Because the whole node re-executes, anything with
side effects outside Postgres — spawning a sandbox container, writing artifacts to
MinIO, charging an API — needs its own idempotency key. The `executions.idempotency_key`
unique index is the pattern; each new side effect needs its own.

**Common mistakes.**
- "The checkpointer makes it idempotent." It makes *resumption* possible; idempotence is
  the node author's job.
- Overwriting a timestamp on retry, which quietly destroys the record of when work
  actually began.

**Related questions.** Why does `resume()` refuse a graph that has already reached END,
rather than doing nothing?

---

## 5. Denormalised columns need a composite foreign key

**Concept.** A denormalised column is a **second source of truth**. Without a constraint
tying it to the first, the two can disagree — and if the denormalised copy is what
authorization reads, the disagreement is a security hole created by the optimisation.

**Where it appears.** `executions.project_id`, and
`executions_investigation_project_fk` pointing at `investigations (id, project_id)`.
The unique key it targets was added to `investigations` in the same change.

**What it shortcuts.** Without it, resolving an execution's owner walks
`executions → plan_versions → plans → investigations → projects → owner_id`. With it,
one indexed read.

**The bug this was, before the loop caught it.** The table originally shipped with two
*independent* foreign keys — `investigation_id → investigations(id)` and
`project_id → projects(id)` — and nothing tying them together:

```sql
-- accepted by the original schema:
INSERT INTO executions (investigation_id, project_id, ...)
VALUES (<investigation in project A>, <project B>, ...);
```

Every authorization query that trusts the shortcut would then grant **project B's owner
access to project A's run**. A cross-project IDOR, created by the performance
optimisation, in a system whose entire value is trustworthiness. Week 2 had already
added `projects (id, owner_id)` for exactly this pattern; week 7's first pass simply
failed to use it.

Fixed with a composite FK, and `test_an_execution_cannot_claim_a_project_its_investigation_does_not_belong_to`
was verified to fail against the old schema before the fix landed.

**Interview answer.** "We denormalise `project_id` onto executions to turn a four-hop
ownership walk into one indexed read. Because that makes it a second source of truth, a
composite foreign key to `investigations (id, project_id)` enforces that the two agree —
otherwise a single bad insert pairs an investigation from one project with another
project's id, and the authz shortcut hands out access across tenants."

**Common mistakes.**
- Denormalising for read performance and relying on application code to keep the copy
  honest. Application code is not the only writer.
- Adding the composite unique key on the parent and then forgetting to point anything at
  it — which is precisely what happened here between weeks 2 and 7.

**Related questions.** Which other tables should carry a denormalised owner as the
schema grows, and what is the target of their composite key?

---

## Session scorecard

| # | Topic | Result |
|---|---|---|
| 1 | Ids in state, not documents | correct; schema-drift-on-resume was the right lead, one supporting point imprecise |
| 2 | Two pools and the self-deadlock | correct and well traced; missing only the ÷2 on pool capacity |
| 3 | Alembic owns the DDL | (a) correct; **(b) wrong — `setup()` does not crash, and the docstring said so too. Both corrected** |
| 4 | Crash mid-node | correct, including the unprompted graph-vs-write idempotency distinction |
| 5 | Denormalised owner | correct — **and found a real cross-project IDOR, now fixed with a composite FK** |

Best session so far. Two things stand out. The graph-is-not-idempotent-only-the-write-is
distinction in §4 was volunteered rather than prompted — that is the exact class of
reasoning the earlier phases kept stopping one step short of. And §5 went past
"explain the pattern" to "check whether the pattern is actually wired", which is what
turned a quiz answer into a schema fix.

The one wrong answer, §3(b), is worth noting for its shape rather than its content: it
was a confident claim about a third-party library's behaviour that took two minutes to
verify and turned out to be false in a direction that made the design *weaker* than
described. Checking beat reasoning, for both of us.
