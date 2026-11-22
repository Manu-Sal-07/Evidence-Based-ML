# Domain Model & Database Schema — V1

**Status:** draft · Phase 0 · 2026-09-06
**Database:** PostgreSQL 16 · migrations via Alembic

---

## 1. Conventions, and why each one was chosen

These are small decisions that are painful to reverse later, so they get decided once, here.

### 1.1 Primary keys: UUIDv7, not UUIDv4, not bigserial

| Option | Pros | Cons |
|---|---|---|
| `bigserial` | Smallest, fastest, perfect index locality | Sequential IDs leak volume ("you have 412 users") and invite enumeration attacks in URLs |
| UUIDv4 | Unguessable, generatable client-side | **Random** — inserts scatter across the B-tree, causing page splits, WAL bloat and a cold buffer cache |
| **UUIDv7** ✅ | Unguessable *and* time-ordered, so inserts append to the right-hand edge like a sequence | Needs a small generator function (or `uuid-ossp`/app-side) |

**This is a real DBMS interview answer.** "We used UUIDv7 because v4's randomness destroys B-tree insert locality and inflates WAL, while v7 keeps the time-ordering that makes a B-tree cheap to append to" is a much better sentence than "we used UUIDs."

### 1.2 Enums: `TEXT` + `CHECK`, not native `ENUM`

Postgres native enums cannot have a value removed and, before PG12, adding one couldn't run inside a transaction — which fights Alembic. `TEXT` with a `CHECK` constraint gives the same integrity with a one-line migration to change it. Native enums win on storage (4 bytes), which is irrelevant here.

### 1.3 `JSONB` only where the shape genuinely varies

`JSONB` for: dataset profiles, plan specs, findings detail, resource usage. These are nested, evolving, and read whole.

**Not** `JSONB` for anything that appears in a `WHERE`, a `JOIN`, or an authorization check. Those get real columns with real indexes and real foreign keys. The failure mode to avoid is a `data JSONB` column that slowly becomes the entire schema with no constraints — the classic "we chose Postgres and then used it as MongoDB" mistake.

Every `JSONB` column has a Pydantic model in the application and is validated on write.

### 1.4 Timestamps

`TIMESTAMPTZ` everywhere, always UTC. `TIMESTAMP` without a zone is a bug waiting for the first deployment outside Asia/Kolkata.

### 1.5 Tenancy shortcut, taken knowingly

`executions`, `evidence` and `claims` carry a denormalised `project_id` even though it is reachable by joining. **Why:** every authorization check is "does this user own the project that owns this row." Without the shortcut, every check is a 3–4 table join on the hot path. The cost is a redundant column that must never disagree with the join path — enforced with a foreign key on the composite `(id, project_id)` of the parent so the database itself makes disagreement impossible, rather than trusting application code.

---

## 2. Entity relationships

```mermaid
erDiagram
    users ||--o{ projects : owns
    users ||--o{ refresh_tokens : has
    projects ||--o{ datasets : contains
    datasets ||--o{ dataset_versions : versions
    dataset_versions ||--|| dataset_profiles : profiled_as
    dataset_versions ||--o{ dataset_findings : yields
    projects ||--o{ investigations : contains
    dataset_versions ||--o{ investigations : analysed_in
    investigations ||--o{ plans : proposes
    plans ||--o{ plan_versions : versions
    plan_versions ||--o{ executions : executed_as
    executions ||--o{ experiments : runs
    experiments ||--o{ experiment_runs : folds
    experiment_runs ||--o{ metrics : measures
    investigations ||--o{ evidence : accumulates
    investigations ||--o{ claims : asserts
    claims }o--o{ evidence : claim_evidence
    investigations ||--o{ skeptic_reports : challenged_by
    investigations ||--o| decisions : concludes
    investigations ||--o{ agent_runs : traced_by
    agent_runs ||--o{ tool_calls : invokes
```

The interesting shape here is **`claims ↔ evidence` as a many-to-many with a `relation` column**. That is the evidence graph, modelled relationally: a single piece of evidence can support one claim and contradict another. Storing this as `supporting_evidence_ids JSONB` would be the easy wrong answer — it kills referential integrity and makes "which claims does this evidence contradict?" an unindexable scan.

---

## 3. Schema

### 3.1 Identity

```sql
CREATE TABLE users (
    id             UUID PRIMARY KEY,
    email          TEXT NOT NULL,
    password_hash  TEXT NOT NULL,           -- argon2id
    role           TEXT NOT NULL DEFAULT 'user'
                   CHECK (role IN ('user','admin')),
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX users_email_lower_uq ON users (lower(email));
```

Case-insensitive uniqueness via a functional index, so `Sri@x.com` and `sri@x.com` cannot both register. Argon2id, not bcrypt: memory-hard, so GPU cracking is far more expensive.

```sql
CREATE TABLE refresh_tokens (
    id            UUID PRIMARY KEY,
    user_id       UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    family_id     UUID NOT NULL,            -- one login session = one family
    token_hash    BYTEA NOT NULL,           -- sha256 of the token; NEVER the token
    expires_at    TIMESTAMPTZ NOT NULL,
    used_at       TIMESTAMPTZ,              -- non-null once rotated
    revoked_at    TIMESTAMPTZ,
    replaced_by   UUID REFERENCES refresh_tokens(id),
    user_agent    TEXT,
    ip            INET,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX refresh_tokens_hash_uq ON refresh_tokens (token_hash);
CREATE INDEX refresh_tokens_family_idx ON refresh_tokens (family_id);
```

**Reuse detection (D6), the part most implementations miss:** if a token arrives whose `used_at` is already set, it was replayed — either the user's cookie was stolen, or the attacker's was. You cannot tell which, so you revoke the **entire family**, force re-login, and write an audit record. This is why `family_id` exists and why rotation without reuse detection is theatre.

Tokens are stored hashed. A database dump must not be a set of working credentials.

### 3.2 Projects and datasets

```sql
CREATE TABLE projects (
    id           UUID PRIMARY KEY,
    owner_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    description  TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at   TIMESTAMPTZ,
    UNIQUE (id, owner_id)                   -- composite target for authz FKs
);
CREATE INDEX projects_owner_idx ON projects (owner_id) WHERE deleted_at IS NULL;

CREATE TABLE datasets (
    id          UUID PRIMARY KEY,
    project_id  UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at  TIMESTAMPTZ,
    UNIQUE (id, project_id)
);
CREATE INDEX datasets_project_idx ON datasets (project_id) WHERE deleted_at IS NULL;
```

**`projects.deleted_at` got its writer in week 15** (`DELETE /api/v1/projects/{id}`, `ProjectRepository.delete`) — built here in week 2/3, with the partial index above already shaped for it, and left unwritten for twelve weeks. `01 roadmap.md` 15.6 asked for the endpoint; designing it is what found the column. Soft, not the `ON DELETE CASCADE` every FK above still carries: nothing under a deleted project is touched, which is the whole reason this was picked over a hard delete — see `PROGRESS.md`, Week 15.

**`datasets.deleted_at` still has no writer.** `DELETE /datasets/{id}` was not in week 15's scope; the column and its partial index remain exactly as unfinished as `projects.deleted_at` was, stated here so the next person to look does not have to rediscover it.

```sql

CREATE TABLE dataset_versions (
    id               UUID PRIMARY KEY,
    dataset_id       UUID NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    version          INTEGER NOT NULL,
    storage_uri      TEXT NOT NULL,          -- s3://bucket/key
    checksum_sha256  BYTEA NOT NULL,
    size_bytes       BIGINT NOT NULL CHECK (size_bytes > 0),
    row_count        BIGINT,
    column_count     INTEGER,
    created_by       UUID NOT NULL REFERENCES users(id),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (dataset_id, version)
);
```

Dataset versions are **immutable and content-addressed by checksum**. Every piece of evidence points at a `dataset_version_id`, so "which exact bytes produced this number" is always answerable. That is what makes provenance real rather than decorative.

```sql
CREATE TABLE dataset_profiles (
    id                  UUID PRIMARY KEY,
    dataset_version_id  UUID NOT NULL UNIQUE
                        REFERENCES dataset_versions(id) ON DELETE CASCADE,
    profile             JSONB NOT NULL,
    profiler_version    TEXT NOT NULL,        -- reproducibility
    computed_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE dataset_findings (
    id                  UUID PRIMARY KEY,
    dataset_version_id  UUID NOT NULL REFERENCES dataset_versions(id) ON DELETE CASCADE,
    code                TEXT NOT NULL,        -- e.g. 'LEAKAGE_TEMPORAL'
    severity            TEXT NOT NULL CHECK (severity IN ('info','warning','critical')),
    column_name         TEXT,
    confidence          NUMERIC(3,2) CHECK (confidence BETWEEN 0 AND 1),
    detail              JSONB NOT NULL DEFAULT '{}'::jsonb,
    detector            TEXT NOT NULL,
    detector_version    TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX dataset_findings_version_idx ON dataset_findings (dataset_version_id, severity);
```

`detector_version` on every finding is what makes the week-5 evaluation harness meaningful — you can compare precision and recall *across detector versions* on the same labelled suite. Without it, you cannot tell whether a change helped.

### 3.3 Investigations and plans

```sql
CREATE TABLE investigations (
    id                  UUID PRIMARY KEY,
    project_id          UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    dataset_version_id  UUID NOT NULL REFERENCES dataset_versions(id),
    user_request        TEXT NOT NULL,
    problem_spec        JSONB,
    status              TEXT NOT NULL DEFAULT 'CREATED' CHECK (status IN (
                          'CREATED','UNDERSTANDING','INVESTIGATING','PLANNING',
                          'AWAITING_APPROVAL','EXECUTING','EVALUATING',
                          'COMPLETED','FAILED','CANCELLED','NEEDS_LLM')),
    thread_id           TEXT,                 -- LangGraph checkpoint thread
    revision_count      INTEGER NOT NULL DEFAULT 0 CHECK (revision_count <= 2),
    created_by          UUID NOT NULL REFERENCES users(id),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX investigations_project_idx ON investigations (project_id, created_at DESC);
```

`revision_count <= 2` is the Skeptic's revision loop bound expressed as a database constraint. An agent loop bounded only in Python is bounded only until a bug removes the bound; a `CHECK` cannot be argued with.

```sql
CREATE TABLE plans (
    id                UUID PRIMARY KEY,
    investigation_id  UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE plan_versions (
    id           UUID PRIMARY KEY,
    plan_id      UUID NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    version      INTEGER NOT NULL,
    spec         JSONB NOT NULL,             -- the declarative PlanSpec (D1)
    rationale    TEXT,
    status       TEXT NOT NULL DEFAULT 'PROPOSED' CHECK (status IN
                   ('PROPOSED','APPROVED','REJECTED','SUPERSEDED')),
    created_by   TEXT NOT NULL CHECK (created_by IN ('planner_agent','user')),
    approved_by  UUID REFERENCES users(id),
    approved_at  TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (plan_id, version),
    -- Corrected in week 6; see the note below.
    CHECK ((status <> 'APPROVED' OR approved_by IS NOT NULL)
       AND (status NOT IN ('PROPOSED','REJECTED') OR approved_by IS NULL)),
    CHECK ((approved_by IS NULL) = (approved_at IS NULL))
);
```

That last `CHECK` makes "approved without an approver" **unrepresentable**. Prefer constraints that make bad states impossible over code that tries to avoid creating them.

**Correction (week 6).** This constraint was originally specified as an equivalence, `CHECK ((status = 'APPROVED') = (approved_by IS NOT NULL))`. Implementing it revealed that the equivalence is too strong: it also requires every *non*-APPROVED row to have a NULL approver, and `APPROVED -> SUPERSEDED` is the transition a revision uses to retire a plan. Under the equivalence, superseding an approved plan must null out `approved_by` — **erasing the record of who approved it.** A constraint written to protect the audit trail would have been the thing destroying it.

The fix is two implications rather than one equivalence. "Approved implies an approver" keeps the property that matters. "Proposed or rejected implies no approver" stops an approval being fabricated on a row that was never approved. `SUPERSEDED` is left unconstrained on purpose, because it is the one status reachable from either side — a plan can be superseded whether or not it was ever approved, and the row should keep whatever approval history it actually has.

Caught by `test_an_approved_plan_may_still_be_superseded`, which exercises the transition directly against Postgres.

**Immutability after approval, enforced in the database (§39):**

```sql
CREATE FUNCTION forbid_approved_plan_mutation() RETURNS TRIGGER AS $$
BEGIN
    IF OLD.status = 'APPROVED' AND NEW.status <> 'SUPERSEDED' THEN
        RAISE EXCEPTION 'plan_version % is approved and immutable', OLD.id;
    END IF;
    IF OLD.status = 'APPROVED' AND NEW.spec IS DISTINCT FROM OLD.spec THEN
        RAISE EXCEPTION 'cannot modify spec of an approved plan_version %', OLD.id;
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql;

CREATE TRIGGER plan_versions_immutable
BEFORE UPDATE ON plan_versions
FOR EACH ROW EXECUTE FUNCTION forbid_approved_plan_mutation();
```

Application-level immutability protects you from your own code paths. A trigger protects you from your own code paths *plus* the migration script, the admin console, and the 2 a.m. `psql` session. Auditability that depends on nobody making a mistake is not auditability.

### 3.4 Execution

```sql
CREATE TABLE executions (
    id               UUID PRIMARY KEY,
    investigation_id UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    plan_version_id  UUID NOT NULL REFERENCES plan_versions(id),
    project_id       UUID NOT NULL REFERENCES projects(id),   -- authz shortcut
    status           TEXT NOT NULL DEFAULT 'CREATED' CHECK (status IN (
                       'CREATED','QUEUED','RUNNING','VALIDATING','COMPLETED',
                       'FAILED','CANCEL_REQUESTED','CANCELLED')),
    idempotency_key  TEXT NOT NULL,
    error_code       TEXT,
    error_detail     JSONB,
    started_at       TIMESTAMPTZ,
    finished_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (idempotency_key)
);

CREATE TABLE experiments (
    id               UUID PRIMARY KEY,
    execution_id     UUID NOT NULL REFERENCES executions(id) ON DELETE CASCADE,
    kind             TEXT NOT NULL CHECK (kind IN ('BASELINE','CANDIDATE')),
    model_key        TEXT NOT NULL,          -- allow-listed key, not a class path
    hyperparams      JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_spec  JSONB NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE experiment_runs (
    id              UUID PRIMARY KEY,
    experiment_id   UUID NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    fold_index      INTEGER,                 -- NULL = holdout / aggregate run
    status          TEXT NOT NULL CHECK (status IN ('RUNNING','COMPLETED','FAILED')),
    resource_usage  JSONB,                   -- peak_rss, cpu_seconds, exit_reason
    artifact_uri    TEXT,
    started_at      TIMESTAMPTZ,
    finished_at     TIMESTAMPTZ,
    UNIQUE (experiment_id, fold_index)
);

CREATE TABLE metrics (
    id                 UUID PRIMARY KEY,
    experiment_run_id  UUID NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    name               TEXT NOT NULL,
    value              DOUBLE PRECISION NOT NULL,
    UNIQUE (experiment_run_id, name)
);
CREATE INDEX metrics_name_idx ON metrics (name);
```

**Two columns were added when this was built in week 9**, and both exist for
the same reason: a stored number is only evidence if you can say what produced
it. `experiments.executor_version` records the version of `ml/training.py`,
and `experiments.sandbox_image` records the image — which is what actually
pins pandas and scikit-learn. Without them, a rerun that disagrees with a
stored result has no explanation, because "the data changed", "our code
changed" and "a library default changed" all look identical.

`metrics.value` also carries a finiteness CHECK, and the way it is written is
worth knowing:

```sql
CHECK (value <> 'NaN'::float8
   AND value <> 'Infinity'::float8
   AND value <> '-Infinity'::float8)
```

The usual portable finiteness test is `value = value`, because IEEE 754 says
NaN equals nothing including itself. **That trick does not work in Postgres.**
Postgres deliberately departs from the standard and defines NaN as equal to
itself and greater than every other value, so that float columns have a total
order for B-tree indexes:

```
SELECT 'NaN'::float8 = 'NaN'::float8;   -- t
```

The first version of the constraint used `value = value` and accepted NaN
silently — a constraint that looks like a control, passes review, and enforces
nothing. It matters because `nan > threshold` is False in Python, so a model
that produced garbage would read to the Skeptic as one that merely
underperformed.

`model_key` is an **allow-listed string** (`'lightgbm_classifier'`), never an importable path. If the LLM could put `sklearn.pipeline.Pipeline` — or anything else — into a field that reaches `importlib`, you have handed it arbitrary code execution through the back door you closed in D1. Storing a key and resolving it through a factory keeps that door shut.

Per-fold metric rows rather than a single averaged number: the Skeptic needs the **variance across folds** to judge whether a 1.5% improvement means anything. Storing only the mean throws away exactly the information the product exists to use.

### 3.5 Evidence graph

```sql
CREATE TABLE evidence (
    id                  UUID PRIMARY KEY,
    investigation_id    UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    project_id          UUID NOT NULL REFERENCES projects(id),
    kind                TEXT NOT NULL,       -- MODEL_COMPARISON, LEAKAGE_SIGNAL, ...
    payload             JSONB NOT NULL,
    -- provenance (§32)
    dataset_version_id  UUID REFERENCES dataset_versions(id),
    execution_id        UUID REFERENCES executions(id),
    experiment_id       UUID REFERENCES experiments(id),
    tool                TEXT NOT NULL,
    tool_version        TEXT NOT NULL,
    parameters          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX evidence_investigation_idx ON evidence (investigation_id, kind);

CREATE TABLE claims (
    id                UUID PRIMARY KEY,
    investigation_id  UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    project_id        UUID NOT NULL REFERENCES projects(id),
    text              TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'PROPOSED' CHECK (status IN
                        ('PROPOSED','SUPPORTED','WEAKLY_SUPPORTED',
                         'UNSUPPORTED','CONTRADICTED')),
    confidence        NUMERIC(3,2) CHECK (confidence BETWEEN 0 AND 1),
    created_by        TEXT NOT NULL CHECK (created_by IN
                        ('planner_agent','skeptic_agent','decision_agent','user')),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE claim_evidence (
    claim_id     UUID NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    evidence_id  UUID NOT NULL REFERENCES evidence(id) ON DELETE CASCADE,
    relation     TEXT NOT NULL CHECK (relation IN ('SUPPORTS','CONTRADICTS')),
    weight       NUMERIC(3,2),
    PRIMARY KEY (claim_id, evidence_id, relation)
);
CREATE INDEX claim_evidence_evidence_idx ON claim_evidence (evidence_id);
```

**One column was added to each of the first two tables when this was built in
week 10**, and both exist for the same reason. `evidence.derivation_key` is
NOT NULL and unique per investigation; `claims.derivation_key` is nullable and
unique per investigation where present. They name what the row was derived
*from* — `MODEL_COMPARISON:<candidate>:<baseline>`, `LEAKAGE_SIGNAL:<finding>`,
`PLAN_RATIONALE:<plan_version>`.

Without them, collection is not idempotent, and it has to be: `collect_evidence`
runs in the same graph run as `execute_plan`, and ADR-004 delivers the resume
job **at least once**. A worker that dies between the evidence write and the
checkpoint write gets the node replayed, and a replay without a key writes a
second row saying exactly the same thing. That is the worst kind of duplicate —
not an error, just a quietly doubled weight of evidence under a Skeptic that
counts facts.

Keying on the derivation rather than on the execution matters for a second
reason that only shows up in week 11: revise-and-rerun gives one investigation
a *second* execution, which re-derives the same `LEAKAGE_SIGNAL` rows from the
same findings. Scoped by execution, that is a unique violation; scoped by
derivation, it is correctly a no-op, because a leakage signal is true of the
dataset version and not of a training run.

The asymmetry between NOT NULL and nullable rests on a Postgres detail worth
knowing: **NULLs are distinct in a unique index.** Every evidence row is
derived from something. A claim may be typed by a human and have no derivation
at all — and because each NULL counts as distinct, one constraint permits any
number of hand-written claims while still binding every derived one. No partial
index is needed; that is the default behaviour.

`evidence.kind` carries no CHECK constraint, unlike almost every other closed
set in this schema, and that is deliberate rather than an omission. Week 10
writes four kinds and week 11 adds more; a CHECK would mean a migration every
time a new class of fact becomes citable. `claims.status` and `claims.created_by`
*do* carry one, because a status is a state machine the verdict policy switches
on — an unexpected value would fall silently through every branch — and an
author is an accountability record, where "some component we did not enumerate
wrote this" is precisely what must be impossible.

Note what `created_by` does **not** include: there is no `evidence_agent`. The
evidence layer records and links; a component that both asserts a claim and
supplies the evidence for it has marked its own homework. The claims written in
week 10 are the *planner's* — its stored `rationale`, verbatim — and the
`SUPPORTS`/`CONTRADICTS` relation is computed from the sign of the measured
delta and the metric registry's `greater_is_better`. The claim is prose; the
edge is arithmetic.

`claim_evidence` is a join table rather than a `claims.evidence_ids UUID[]`,
and the four reasons are worth having ready: the relation is a property of the
edge and not of either endpoint; an array element cannot be foreign-keyed, so
the array could name evidence that was never written; "what else does this
evidence bear on?" becomes a scan with an array containment operator instead of
an index lookup; and appending one edge rewrites the whole claim row, so two
writers linking different evidence to the same claim lose one of the two
writes.

### 3.6 Skeptic and decision

```sql
CREATE TABLE skeptic_reports (
    id                UUID PRIMARY KEY,
    investigation_id  UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    execution_id      UUID NOT NULL REFERENCES executions(id),
    verdict           TEXT NOT NULL CHECK (verdict IN
                        ('SUPPORTED','WEAKLY_SUPPORTED','UNSUPPORTED','CONTRADICTED')),
    findings          JSONB NOT NULL,        -- [{check, severity, detail, evidence_id}]
    narrative         TEXT,                  -- LLM prose ONLY
    policy_version    TEXT NOT NULL,         -- which verdict rules produced this
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE decisions (
    id                UUID PRIMARY KEY,
    investigation_id  UUID NOT NULL UNIQUE REFERENCES investigations(id) ON DELETE CASCADE,
    recommendation    TEXT NOT NULL,
    confidence        TEXT NOT NULL CHECK (confidence IN ('low','medium','high')),
    reasoning         TEXT NOT NULL,
    tradeoffs         JSONB NOT NULL DEFAULT '[]'::jsonb,
    limitations       JSONB NOT NULL DEFAULT '[]'::jsonb,
    next_steps        JSONB NOT NULL DEFAULT '[]'::jsonb,
    cited_evidence    UUID[] NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

`policy_version` on the report is the difference between an auditable system and a plausible one: a verdict from six weeks ago can be re-derived from its findings using the rules that were actually in force at the time. `cited_evidence` is validated on write — every ID must exist and belong to the same investigation. **An LLM that cites evidence which does not exist fails the write.** That is the output guardrail from §16, implemented as a constraint rather than a hope.

### 3.7 The job queue

```sql
CREATE TABLE jobs (
    id                UUID PRIMARY KEY,
    type              TEXT NOT NULL CHECK (type IN
                        ('profile_dataset','run_investigation','resume_investigation')),
    payload           JSONB NOT NULL,
    status            TEXT NOT NULL DEFAULT 'QUEUED' CHECK (status IN
                        ('QUEUED','RUNNING','COMPLETED','FAILED','DEAD',
                         'CANCEL_REQUESTED','CANCELLED')),
    priority          SMALLINT NOT NULL DEFAULT 100,
    attempts          SMALLINT NOT NULL DEFAULT 0,
    max_attempts      SMALLINT NOT NULL DEFAULT 3,
    idempotency_key   TEXT NOT NULL,
    run_after         TIMESTAMPTZ NOT NULL DEFAULT now(),
    lease_expires_at  TIMESTAMPTZ,
    locked_by         TEXT,
    last_error        TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- A job holds a lease exactly when it is being worked on. An equivalence,
    -- not an implication: a RUNNING row with no expiry is a job no reaper can
    -- recover, and a QUEUED row with a stale expiry is one the reaper keeps
    -- "recovering" forever.
    CONSTRAINT jobs_lease_consistency_check CHECK
        ((status IN ('RUNNING','CANCEL_REQUESTED')) = (lease_expires_at IS NOT NULL)),
    CONSTRAINT jobs_locked_by_check CHECK
        (status NOT IN ('RUNNING','CANCEL_REQUESTED') OR locked_by IS NOT NULL)
);
-- Partial: "one *outstanding* job per key", not "one ever". See below.
CREATE UNIQUE INDEX jobs_idempotency_uq ON jobs (idempotency_key)
    WHERE status IN ('QUEUED','RUNNING','CANCEL_REQUESTED');
CREATE INDEX jobs_claim_idx ON jobs (priority, run_after)
    WHERE status = 'QUEUED';
CREATE INDEX jobs_lease_idx ON jobs (lease_expires_at)
    WHERE status IN ('RUNNING','CANCEL_REQUESTED');
```

**Two corrections made when this was built in week 8**, recorded here rather
than left for someone to discover by diffing the migration.

*`CANCEL_REQUESTED` and `CANCELLED` were added to the status set.* As
originally specified, cancellation lived only on `executions`. That fails in
two ways. A QUEUED job that is cancelled must never start, and nothing
downstream can express that — by the time a handler could consult an
execution's status, a worker has already claimed the job and begun the work
the user withdrew. And `profile_dataset` produces no execution row at all, so
cancellation modelled only there would be a feature that silently does not
exist for two of the three job types. Cancellation belongs on the job.

*The idempotency index is partial.* As written, `CREATE UNIQUE INDEX ... ON
jobs (idempotency_key)` is unique over all time, which makes a key single-use
forever. That is right for `executions` — approving a plan version twice must
never produce two runs — but wrong for a queue: re-profiling a version after a
profiler upgrade would be permanently blocked by a COMPLETED row from last
month. Restricting the index to live statuses gives the invariant that was
actually wanted, and it is also what makes `ON CONFLICT DO NOTHING` meaningful
on the enqueue path.

The claim query:

```sql
WITH claimed AS (
    SELECT id FROM jobs
    WHERE status = 'QUEUED' AND run_after <= now()
    ORDER BY priority, run_after
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
UPDATE jobs j
SET status = 'RUNNING',
    locked_by = $1,
    lease_expires_at = now() + interval '5 minutes',
    attempts = attempts + 1,
    updated_at = now()
FROM claimed c WHERE j.id = c.id
RETURNING j.*;
```

Four things to be able to explain about this query, because all four are asked in interviews:

1. **`SKIP LOCKED`** — without it, ten workers serialise behind one row lock and your queue has a concurrency of one. With it, each worker skips rows another worker already holds. This is the entire trick.
2. **The partial indexes** — `WHERE status = 'QUEUED'` keeps the index proportional to the *backlog*, not to the table. After a month of history the queue is millions of completed rows and a handful of pending ones; a full index would make every claim slower over time while a partial index stays constant. This is a genuinely good `EXPLAIN ANALYZE` demo for the README.
3. **The lease, not a lock** — a held row lock dies with the connection, but a crashed worker's *lease* is a timestamp a reaper can see. `UPDATE jobs SET status='QUEUED' WHERE status='RUNNING' AND lease_expires_at < now()` recovers orphaned work. Long jobs must heartbeat the lease forward or they get stolen mid-run.
4. **`attempts` incremented at claim time, not at failure time** — a worker that is OOM-killed never gets to run its failure handler. Counting at claim time means even a hard kill is counted, so poison jobs eventually hit `max_attempts` and go `DEAD` instead of looping forever. The reaper carries the same rule: a reaped job whose attempts are already spent goes `DEAD` rather than back to `QUEUED`, or a job that reliably kills its worker would be reaped and re-killed forever.

A fifth, learned while building it: **every terminal write is guarded by `AND locked_by = :worker_id`.** A worker can lose its lease without noticing — pause it long enough (a stop-the-world GC, a hypervisor migration) and the reaper concludes it died, requeues the job, and a second worker claims it. An unguarded `UPDATE ... SET status='COMPLETED'` from the first worker would then stamp a terminal status over a job another process is actively running, and the second worker's result would land on a row nobody believes is in flight. With the guard the stale write affects zero rows and the worker is told so.

**Delivery semantics, stated precisely:** the queue is at-least-once. Effectively-once comes from the consumer being idempotent — the unique index on `executions.idempotency_key` means a duplicate delivery hits a constraint violation instead of training a second model. *Never* check with `SELECT ... IF NOT EXISTS` then `INSERT`; that is a TOCTOU race that two concurrent workers will lose. Let the database's unique index be the arbiter and catch the violation.

### 3.8 Observability and audit

Built in week 14 (migration `d7a2e5f1c083`). The DDL below is what shipped;
three things changed from the original specification, each for a reason
recorded here rather than silently:

- **`agent_runs.cost_usd` was removed.** `01 roadmap.md` §5: store tokens,
  not money. Token counts are a fact the provider reports; a price is a
  number on a price sheet that changes without notice. Cost is computed at
  read time (`domain/usage.py`) from `LLM_PRICES`, and a model with no
  configured rate shows an *unknown* cost, never zero.
- **`BUDGET_EXCEEDED` is not an allowed status**, and the "sum `cost_usd`
  before each LLM node" budget below is **not built**. A status value nothing
  writes would be a promise in a CHECK clause. When a budget is built it
  sums `prompt_tokens + completion_tokens`, and gets its status back.
- **`audit_logs.ip` was replaced by `correlation_id`.** Behind Caddy,
  `request.client.host` is the proxy's own address, so every row would carry
  the same wrong IP. `correlation_id` joins a row to the logs for the same
  request, which is what `CONTEXT.md` §87 asks for.

`tool_calls` is still absent, deliberately: there is no general tool-calling
layer to populate it (`01 roadmap.md` §5). Its specification is kept below
for when there is.

```sql
CREATE TABLE agent_runs (
    id                UUID PRIMARY KEY,
    investigation_id  UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    node              TEXT NOT NULL,
    kind              TEXT NOT NULL CHECK (kind IN ('LLM','DETERMINISTIC')),
    model             TEXT,                 -- as the provider reported it
    llm_calls         INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('OK','FAILED','ERROR')),
    error             TEXT,                 -- a node error code or exception class, never a message
    correlation_id    TEXT,
    started_at        TIMESTAMPTZ NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (llm_calls >= 0 AND prompt_tokens >= 0 AND completion_tokens >= 0 AND duration_ms >= 0),
    -- the node table's labels, enforced: a DETERMINISTIC node cannot record a model call
    CONSTRAINT agent_runs_deterministic_has_no_tokens
        CHECK (kind = 'LLM' OR (llm_calls = 0 AND prompt_tokens = 0 AND completion_tokens = 0))
);
CREATE INDEX agent_runs_investigation_idx ON agent_runs (investigation_id, started_at);

CREATE TABLE audit_logs (
    id             UUID PRIMARY KEY,
    actor_user_id  UUID REFERENCES users(id),      -- no ON DELETE: never removed as a side effect
    action         TEXT NOT NULL,                  -- allow-listed in domain/entities.py::AuditAction
    resource_type  TEXT NOT NULL,
    resource_id    UUID,                           -- polymorphic, so no FK; outlives its resource
    result         TEXT NOT NULL CHECK (result IN ('SUCCESS','DENIED')),
    correlation_id TEXT,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX audit_logs_actor_idx ON audit_logs (actor_user_id, created_at DESC);
CREATE INDEX audit_logs_resource_idx ON audit_logs (resource_type, resource_id, created_at DESC);
-- BEFORE UPDATE OR DELETE (row) and BEFORE TRUNCATE (statement) triggers both raise.

-- Not built (no tool-calling layer exists):
CREATE TABLE tool_calls (
    id              UUID PRIMARY KEY,
    agent_run_id    UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    tool            TEXT NOT NULL,
    args            JSONB NOT NULL,
    allowed         BOOLEAN NOT NULL,
    policy_decision JSONB NOT NULL,
    duration_ms     INTEGER,
    status          TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

**`agent_runs` is one row per node *execution*, and deliberately not
idempotent.** Every other table here is made idempotent so that at-least-once
delivery changes nothing on a redelivery. This one is a ledger: a node
redelivered after a lease reap really ran twice and really spent twice, and a
ledger that deduplicated attempts would under-report cost in exactly the runs
that went wrong. Rows are written in their own transaction, so a node whose
work rolled back still records what it spent.

**`audit_logs` has two write paths.** A SUCCESS row is staged in the same
transaction as the change it describes (the outbox argument again: written
after the commit, a crash in between leaves an action with no record). A
DENIED row rolls back whatever the refused request had staged, then commits
alone, before the error is raised — the same move refresh-token reuse
detection already made for the family revocation.

**One ORM trap, found building this.** SQLAlchemy's unit of work orders
INSERTs across mappers by foreign key only when a `relationship()` declares
the dependency; otherwise it falls back to an internal mapper order. That put
`audit_logs` before `users`, and `register` — which inserts both in one
transaction — failed its own FK at commit. `AuditLogRow.actor` exists for
that side effect alone.

`tool_calls.allowed = FALSE` rows would be the *denied* attempts, which is
what would let you show that a policy engine actually fires.

**LangGraph checkpoints** live in tables managed by its Postgres saver. We do not hand-model them; we do own the retention policy (drop checkpoints for investigations completed more than 30 days ago).

---

## 4. Index strategy

Every index below exists for a named query. Any index that cannot name its query gets deleted — an unused index costs write throughput and disk on every single insert and buys nothing.

| Index | Serves |
|---|---|
| `users(lower(email))` unique | login |
| `refresh_tokens(token_hash)` unique | refresh + reuse detection |
| `projects(owner_id) WHERE deleted_at IS NULL` | list my projects |
| `datasets(project_id) WHERE deleted_at IS NULL` | list datasets in project |
| `investigations(project_id, created_at DESC)` | investigation list, newest first |
| `dataset_findings(dataset_version_id, severity)` | findings panel, criticals first |
| `jobs(priority, run_after) WHERE status='QUEUED'` | the claim query |
| `jobs(lease_expires_at) WHERE status='RUNNING'` | the reaper |
| `evidence(investigation_id, kind)` | evidence panel |
| `claim_evidence(evidence_id)` | reverse lookup: what does this evidence affect |
| `audit_logs(actor/resource, created_at DESC)` | audit queries |

Week 4 task: run `EXPLAIN ANALYZE` on each of these against seeded data and put the plans in `docs/architecture/query-plans.md`. Showing a real plan that changed from `Seq Scan` to `Index Scan` — with the timing — is worth more in an interview than any amount of asserting that you understand indexing.

---

## 5. Deliberately deferred

- **Partitioning** `audit_logs` / `metrics` by month — no volume justifies it yet. Revisit at ~10M rows.
- **Row-level security** — application-layer authorization is sufficient for single-tenant-per-user; RLS is the answer for real multi-tenancy.
- **Read replicas** — no measured read pressure. ADR-002 records the trigger condition.
- **pgvector / RAG tables** — out of V1 scope entirely.
