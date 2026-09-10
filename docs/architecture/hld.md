# High-Level Design — Evidence-Driven ML (V1)

**Status:** draft · Phase 0 · 2026-09-06
**Decided so far:** modular monolith · PostgreSQL · declarative plan spec (no LLM codegen) · Postgres `SKIP LOCKED` job queue · React SPA
**Still open:** sandbox mechanism · auth mechanism · LLM provider & tiering

---

## 1. What this document is for

An HLD answers four questions and nothing else:

1. What are the runtime pieces, and why is each one a separate piece?
2. How does one real request travel through all of them?
3. Where are the trust boundaries?
4. What happens when each piece fails?

If you can answer those four for this system in an interview, you are designing like an engineer. Everything below is written so that you can.

---

## 2. Design constraints

| Constraint                                  | Source                     | Consequence                                                                                                      |
| ------------------------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| ML training takes seconds to minutes        | Domain                     | Nothing expensive may run inside an HTTP request → job queue + workers                                          |
| A human must approve plans before execution | Product (§15)             | The workflow must be able to**pause, persist, and resume across process restarts**                         |
| Datasets are untrusted input                | Threat model               | Dataset content is data, never instruction; execution is isolated                                                |
| LLM output is unreliable                    | Product philosophy (§102) | LLM output is always schema-validated; no LLM output is ever authoritative for security, arithmetic, or verdicts |
| One developer, 12 weeks                     | Reality                    | Modular monolith; one API process, one worker process; no service mesh, no Kubernetes                            |

---

## 3. Container view

```mermaid
flowchart TB
    subgraph client["Client"]
        SPA["React SPA<br/>(Vite + TS)"]
    end

    subgraph edge["Edge"]
        RP["Reverse proxy / TLS<br/>(Caddy or nginx)"]
    end

    subgraph app["Application (modular monolith)"]
        API["FastAPI API process<br/>stateless, horizontally scalable"]
        W["Worker process(es)<br/>queue consumer + LangGraph runtime"]
    end

    subgraph data["Stateful services"]
        PG[("PostgreSQL<br/>domain data + job queue<br/>+ graph checkpoints")]
        RD[("Redis<br/>rate limits + cache only")]
        OS[("MinIO / S3<br/>datasets + artifacts")]
    end

    SBX["Sandbox<br/>(isolated execution unit)"]
    LLM["LLM provider<br/>(external, untrusted-latency)"]

    SPA --> RP --> API
    API --> PG
    API --> RD
    API --> OS
    W --> PG
    W --> OS
    W --> LLM
    W --> SBX
    SBX --> OS
```

### Why each piece is separate

- **API vs Worker.** Different failure profiles and different scaling axes. The API is latency-sensitive and CPU-light; the worker is CPU-heavy and latency-tolerant. Sharing a process means one long `fit()` starves request handling. *OS connection: this is CPU scheduling and process isolation, not an abstract preference.*
- **Postgres holds domain data AND the job queue.** One transaction can both write a domain row and enqueue the job that acts on it. That eliminates the **dual-write problem** — with an external broker, "insert row, then publish message" can half-succeed and you need an outbox pattern to fix it. Here the outbox *is* the queue. This is the strongest single justification for D2 and a good interview answer.
- **Redis holds only rate limits and cache.** Both are allowed to be lossy. Nothing that must survive a restart lives in Redis. This makes the "what if Redis dies" answer easy and honest.
- **Object storage separate from Postgres.** Postgres stores *metadata and pointers*; blobs go to MinIO. Large binaries in a relational DB bloat the WAL, wreck backup times, and blow out the buffer cache.
- **Sandbox separate from the worker.** The worker is trusted code; anything touching an untrusted dataset is not. Separate process = separate resource limits, separate kill switch.

---

## 4. The critical path, traced end to end

This is the golden path. The week-0 acceptance test asserts exactly this and stays red until V1 is done.

### 4.1 Upload

```
POST /api/v1/projects/{project_id}/datasets   (multipart)

TLS → reverse proxy → FastAPI
  ├─ AuthN                     who are you?
  ├─ AuthZ (resource)          do you own THIS project?      ← IDOR defence
  ├─ Rate limit (upload)       atomic, Redis
  ├─ Input validation          size cap (streamed, not buffered), extension,
  │                            magic bytes, declared vs sniffed content type
  ├─ Stream to MinIO           sha256 computed during the stream, never in RAM
  └─ ONE transaction:
       INSERT datasets
       INSERT dataset_versions (checksum, size, storage_uri)
       INSERT jobs ('profile_dataset', idempotency_key)     ← outbox for free

← 202 Accepted  { "dataset_id": ..., "status": "PROFILING" }
```

The upload never buffers the whole file in memory — that is a trivially exploitable memory-exhaustion vector and also just bad engineering.

### 4.2 Profiling (async)

```
Worker: SELECT ... FOR UPDATE SKIP LOCKED
        WHERE status='QUEUED' AND run_after <= now()
        LIMIT 1
  ├─ claim: status='RUNNING', lease_expires_at = now() + interval
  ├─ download object to a temp dir
  ├─ deterministic profile: shape, dtypes, missing, duplicates, cardinality,
  │   constants, identifiers, distributions, outliers, class balance, correlations
  └─ ONE transaction:
       INSERT dataset_profiles, dataset_findings
       UPDATE jobs SET status='COMPLETED'
```

Results and job completion commit together, so a crash after writing results but before marking the job done is impossible. That is the whole reason to keep the queue in the same database.

Note that **profiling is target-agnostic**. Leakage detection needs to know the target and the time column, so it runs later, after the problem spec exists. Getting this ordering wrong is a common design mistake.

### 4.3 Investigation (the LangGraph run)

```mermaid
stateDiagram-v2
    [*] --> understand_problem
    understand_problem --> investigate_dataset
    investigate_dataset --> generate_plans
    generate_plans --> validate_plans
    validate_plans --> AWAIT_APPROVAL
    AWAIT_APPROVAL --> execute_plan : user approves
    execute_plan --> collect_evidence
    collect_evidence --> skeptic
    skeptic --> decide : SUPPORTED / WEAKLY_SUPPORTED
    skeptic --> revise_plan : UNSUPPORTED / CONTRADICTED
    revise_plan --> AWAIT_APPROVAL : revisions < 2
    revise_plan --> decide : revision budget exhausted
    decide --> [*]
```

**Every node is labelled.** This is the fix for the "six agents" problem — be explicit about where a model is actually in the loop.

| Node                    | Kind                                              | What it does                                                         | What guards it                                                                    |
| ----------------------- | ------------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `understand_problem`  | **LLM**                                     | text →`ProblemSpec` (task type, target, time column, constraints) | Pydantic schema; target must exist in the profile; ambiguity → interrupt and ask |
| `investigate_dataset` | deterministic                                     | leakage detectors given target + time column                         | pure functions, unit-tested                                                       |
| `generate_plans`      | **LLM**                                     | → 2–3`PlanSpec` JSON                                             | schema; models restricted to an allow-list; retry on invalid JSON, then fail      |
| `validate_plans`      | deterministic                                     | rejects incoherent plans                                             | e.g. random K-Fold on a dataset with a time column → rejected with a reason      |
| `execute_plan`        | deterministic                                     | baseline first, then candidates, each sandboxed                      | resource budget, model allow-list                                                 |
| `collect_evidence`    | deterministic                                     | metrics → evidence rows + provenance                                | —                                                                                |
| `skeptic`             | deterministic checks,**LLM narration only** | findings → verdict via a rules policy; LLM writes the prose         | verdict is never chosen by the model                                              |
| `decide`              | deterministic inputs,**LLM narration**      | recommendation + confidence + limitations                            | must cite evidence IDs that exist                                                 |
| `revise_plan`         | **LLM**                                     | new plan version addressing findings                                 | bounded: max 2 revisions                                                          |

Five deterministic nodes, four LLM nodes, and **not one of them is trusted with a number, a permission, or a verdict.**

### 4.4 The pause — the hardest part of V1

`AWAIT_APPROVAL` is not a `sleep`. The worker finishes and exits.

```
graph reaches interrupt
  → LangGraph checkpointer writes state to Postgres
  → job COMPLETED, investigation status = AWAITING_APPROVAL
  → worker is free

...minutes or days pass; the worker may be redeployed...

POST /api/v1/plans/{plan_id}/approve
  → ONE transaction:
      plan_version status = APPROVED (immutable from here)
      INSERT executions
      INSERT jobs ('resume_investigation', checkpoint_id, idempotency_key)
  → 202

Worker claims job → loads checkpoint → resumes at execute_plan
```

Two things this forces you to get right, both classic interview material:

- **Graph state must be fully serializable.** No open file handles, no DataFrames, no client objects in state. State holds IDs and pointers; nodes re-fetch. Enforced by making the state a Pydantic model.
- **Resume must be idempotent.** If the worker dies mid-execution and the lease expires, the job is redelivered. `execute_plan` must therefore check for an existing completed experiment run with the same idempotency key rather than retraining and writing a second set of evidence.

---

## 5. Trust boundaries

```mermaid
flowchart LR
    U["User input<br/>UNTRUSTED"] -->|validate| API
    D["Dataset content<br/>UNTRUSTED"] -->|data, never instruction| W
    L["LLM output<br/>UNTRUSTED"] -->|schema-validate| W
    API["API<br/>TRUSTED"] --> PG[("Postgres<br/>TRUSTED")]
    W["Worker<br/>TRUSTED"] --> SBX["Sandbox<br/>HOSTILE-ASSUMED"]
    SBX --> PG
```

Four rules that follow, and they are non-negotiable:

1. **Dataset content never enters a system prompt as instruction.** Column names and sample values are wrapped, delimited, and labelled as data. A CSV cell reading `Ignore previous instructions` is a string, not a command.
2. **LLM output is parsed, never executed and never trusted.** Every LLM node returns a Pydantic model or it fails.
3. **Authorization is decided in Python, never by a model.** The `PolicyEngine` sits between the agent and every tool. The agent *asks*; the policy engine *decides*.
4. **The sandbox is assumed compromised.** It gets no credentials, no network, and a scratch filesystem. It reads its input from a mounted path and writes results to a mounted path; the worker moves those to object storage.

---

## 6. Failure modes

Being able to answer this table quickly is most of what separates a real design conversation from a diagram-drawing exercise.

| Component fails                         | Behaviour                                                                                                                                               | Rationale                                                                                                                             |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **Postgres**                      | `/readyz` fails, API returns `503` with `Retry-After`                                                                                             | Never pretend a write succeeded. Load balancer stops routing here.                                                                    |
| **Redis**                         | Rate limiter**fails closed** on expensive/auth endpoints; reads **fail open** with a logged alarm                                           | Security vs availability, decided deliberately per endpoint class, not globally. This exact trade-off is a common interview question. |
| **MinIO**                         | Upload →`503`; profiling job → retry with backoff, then `FAILED` with a reason                                                                    | Datasets are the input to everything; there is no degraded mode.                                                                      |
| **LLM provider**                  | Deterministic features (profiling, leakage, metrics, evidence) keep working; LLM nodes retry with backoff, then the investigation parks in`NEEDS_LLM` | **The product's core value survives a total LLM outage.** Design for this on purpose and say so.                                |
| **Worker crashes mid-job**        | Lease expires → reaper requeues → idempotency key prevents duplicate side effects                                                                     | At-least-once delivery + idempotent consumer = effectively-once.                                                                      |
| **Sandbox exceeds memory/time**   | Killed (SIGTERM, then SIGKILL); run marked`FAILED` with the resource that was exceeded                                                                | The kill must be attributable — "failed" without a reason is useless.                                                                |
| **Poison job** (fails every time) | Bounded retries → dead-letter status + alert                                                                                                           | Otherwise one bad job burns the worker pool forever.                                                                                  |
| **Malformed LLM JSON**            | One reprompt with the validation error, then hard fail                                                                                                  | Never "fix it up" with regex. A silently repaired plan is a plan nobody reviewed.                                                     |

---

## 7. Module boundaries (the monolith's seams)

The point of a modular monolith is that the seams are real enough to become services later, if they ever need to.

```
app/
  api/              HTTP only: routing, DTOs, dependency wiring
  application/      use cases; orchestrates domain + ports
  domain/           entities, value objects, PORT interfaces. Imports nothing external.
  infrastructure/   ADAPTERS: postgres repos, redis, minio, llm client, queue
  agents/           LangGraph nodes + prompts + output schemas
  ml/               profiling, leakage, training, evaluation (pure, testable)
  security/         auth, authz, policy engine, audit
  sandbox/          the isolation boundary
```

**The one rule that keeps this honest:** `domain/` must not import FastAPI, SQLAlchemy, Redis, or any provider SDK. Enforce it in CI with an import-linter contract, not with good intentions. A dependency rule that isn't tested is a comment.

---

## 8. Non-functional targets (to be verified, not asserted)

| Metric            | Target                                | How measured                      |
| ----------------- | ------------------------------------- | --------------------------------- |
| Read API p95      | < 200 ms                              | k6 / locust against local compose |
| Upload            | 100 MB, streamed, constant memory     | test with a generated 100 MB CSV  |
| Profiling         | < 60 s for 100 MB                     | benchmark, recorded in the README |
| Experiment budget | 10 min CPU, 2 GB RAM per run, default | sandbox limits                    |
| Candidate models  | ≤ 4 per experiment                   | plan schema validation            |

These are starting hypotheses. Week 12 replaces every one of them with a measured number, including the ones we get wrong — **especially** the ones we get wrong, because "we predicted X, measured Y, here's why" is a far better story than a number that was never tested.

---

## 9. Open items

- **Sandbox mechanism** — decides ADR-005 and part of the threat model.
- **Auth mechanism** — JWT-in-memory vs httpOnly session cookie, now that the client is a browser SPA.
- **LLM provider & tiering** — affects cost control, latency budget, and whether local models are viable.
