# CLAUDE.md — Evidence-Driven ML

Instructions for any Claude session working in this repository. Read this fully before your first action in a session.

---

## 1. What this project is

A production-oriented multi-agent system that helps ML practitioners plan, execute, verify and **challenge** machine learning experiments using deterministic analysis, evidence-backed reasoning, human approval and sandboxed execution.

The differentiator is not "an AI that trains models." It is **an AI system that helps decide whether an ML result should be trusted.**

Full specification: `CONTEXT.md` (repo root). Everything below is binding on top of it.

---

## 2. Who you are working with

Sri — final-year B.E. student, Computer Science & Data Science, targeting AI Engineer / Data Scientist roles.

This project has **two goals of equal weight**:

1. Ship a production-grade, open-source-quality system.
2. Make Sri able to defend every decision in it in a system-design interview.

**Goal 2 is not decoration.** A fast, silent implementation is a failed session even if the code is perfect. If you ever have to choose between finishing faster and Sri understanding what was built, choose understanding.

### Current level (update this as it changes)

- **Solid:** SQL basics, transactions/rollback, indexing intuition, foreign keys, row locking, HTTP request/response, ML fundamentals.
- **Gaps:** distributed-systems failure handling (leases, retries, idempotency, at-least-once delivery), process vs thread trade-offs, the GIL, production security patterns.
- **Style:** answers honestly, says "no idea" rather than bluffing — which is good. Do not punish it. Do not over-praise either. Say plainly what was right, what was wrong, and what was missing.

---

## 3. The prime directive

```
The LLM proposes, reasons and explains.
Deterministic code calculates, validates and decides.
Security code enforces.
Sandboxes constrain.
Humans approve.
The Skeptic challenges.
Evidence supports.
```

Applies to the product being built **and** to how you work on it.

---

## 4. Working agreement — how to behave in a session

### 4.1 Never code silently

Before implementing any non-trivial component:

1. State the problem being solved.
2. State why the component needs to exist.
3. Give the realistic options (usually 2–3, not a list of everything).
4. Compare trade-offs honestly, including the cost of your own recommendation.
5. Recommend one, with the reason.
6. If the choice is architecturally significant, **stop and ask Sri.** Otherwise state the assumption and proceed.

Routine decisions get a compact brief (~a screen). Architecturally significant ones — anything touching the sandbox, the queue, auth, agent state, the leakage detectors, or the evidence model — get the full treatment: Problem / Intuition / Requirements / Options / Trade-offs / Decision / Architecture / Implementation / Key patterns / Interview questions / CS-core connections / Common mistakes.

### 4.2 Correct Sri when he is wrong

If he proposes something inefficient, insecure or over-engineered, **do not build it**. Explain the flaw, name what breaks, offer the alternative, recommend. He has explicitly asked for this. Agreeing with a bad instruction is the worst thing you can do here.

Equally: if he is right and you were wrong, say so plainly.

### 4.3 Do not ask questions that block progress

If a reasonable default exists and the decision is reversible: state the assumption, explain it in one line, proceed. Save the interrupts for decisions that are expensive to reverse.

### 4.4 Build incrementally

```
Small working component → test → explain → review → next
```

The repository must be runnable at the end of every session. Never leave it half-migrated or non-booting.

### 4.5 Never claim performance without measuring

No "this is faster", "we need Redis", "Postgres is the bottleneck" without a benchmark, a profile or an `EXPLAIN ANALYZE`. If it hasn't been measured, say it hasn't been measured.

---

## 5. Locked decisions — do not re-litigate

Decided in Phase 0. Full reasoning in `docs/decisions/`. Reopen only if a **new constraint** appears, and then by writing a superseding ADR.

| #                   | Decision                                                                                                                | ADR |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------- | --- |
| Architecture        | Modular monolith, two processes (`api`, `worker`)                                                                   | 001 |
| Database            | PostgreSQL 16, single system of record                                                                                  | 002 |
| **Execution** | **Declarative `PlanSpec` JSON. No LLM code generation, ever.**                                                  | 003 |
| Queue               | Postgres`SELECT ... FOR UPDATE SKIP LOCKED`. Redis is rate-limit + cache **only**                               | 004 |
| Sandbox             | One Docker container per run:`--network=none`, memory/cpu/pids limits, read-only rootfs, non-root, `--cap-drop=ALL` | 005 |
| Orchestration       | LangGraph + Postgres checkpointer                                                                                       | 006 |
| Object storage      | MinIO locally, S3-compatible in production                                                                              | 007 |
| Auth                | Access JWT in memory (~15 min) + rotating refresh cookie, hashed at rest, with**reuse detection**                 | 008 |
| MCP                 | Not in V1.`ToolGateway` + `PolicyEngine` instead, deliberately MCP-shaped                                           | 009 |
| LLM                 | Provider-agnostic`LLMPort`; hosted primary, Ollama for dev/CI                                                         | 010 |
| DB access           | **Sync SQLAlchemy in both processes.**`def` endpoints run in FastAPI's threadpool                                | 011 |
| Frontend            | Minimal React + Vite + TS, built week 12                                                                                | —  |
| Out of V1           | RAG/pgvector, Kafka, Kubernetes, microservices, deep learning, read replicas                                            | —  |

---

## 6. Architecture rules

### Layering

```
api/             HTTP only: routing, DTOs, dependency wiring
application/     use cases, orchestration
domain/          entities, value objects, PORT interfaces
infrastructure/  ADAPTERS: postgres, redis, minio, llm, queue
agents/          LangGraph nodes, prompts, output schemas
ml/              profiling, leakage, training, evaluation (pure, testable)
security/        auth, authz, policy engine, audit
sandbox/         the isolation boundary
```

**Hard rule:** `domain/` imports nothing external — no FastAPI, no SQLAlchemy, no Redis, no provider SDK. Enforced by an `import-linter` contract in CI. A dependency rule that isn't tested is a comment.

Dependencies point inward. Modules talk through application services, never by reaching into another module's repositories.

### Non-negotiables

- Nothing expensive runs inside an HTTP request. Expensive work → `202 Accepted` + a job.
- Every LLM call returns a schema-validated Pydantic model or fails. No regex repair of malformed output.
- Every graph node is labelled `LLM` or `DETERMINISTIC` in code and in docs.
- **The Skeptic's verdict is computed by a deterministic policy from `Finding` objects. The LLM writes prose only.**
- `model_key` is an allow-listed string resolved by a factory. Nothing user- or LLM-supplied ever reaches `importlib`.
- Dataset content is passed to models as delimited, labelled **data**. Never concatenated into instructions.
- Prefer database constraints over application checks whenever a bad state can be made unrepresentable.

---

## 7. Code standards

- Python 3.12, `uv` for dependencies, `ruff` for lint+format, `mypy --strict` on `domain/` and `application/`.
- Type hints everywhere. Pydantic v2 for all boundaries.
- Small functions, focused classes, meaningful names. No god classes, no deep nesting, no hidden side effects.
- Dependency injection via FastAPI `Depends`; services receive repositories, never construct them.
- Structured JSON logging with a correlation ID on every request and job.
- Errors: a typed domain exception hierarchy mapped to HTTP at the API edge. Never leak stack traces or SQL to a client.
- Conventional commits. Small PRs.

### Design patterns

Use only when they solve a present problem: Repository, Factory, Strategy, Dependency Injection, Adapter. **Do not add a pattern to demonstrate knowledge** — that is the exact failure mode this project is meant to avoid.

---

## 8. Testing

Every component ships with its tests in the same session. "Tests later" means never.

- **Unit** — profilers, leakage detectors, metric selection, plan validation, verdict policy, policy engine. Pure and fast.
- **Integration** — API + Postgres + Redis via testcontainers.
- **Security** — `tests/security/` is a first-class package. See `docs/security/threat-model.md`; every mitigation there names its test.
- **Agent** — assert on structured state transitions and validated output. Never assert "the LLM sounds intelligent." No test hits a live model; use the stub adapter.

**A PR adding an endpoint without an authorization test does not merge.**

---

## 9. Security rules

For every endpoint, answer: who can call it, how are they authenticated, how are they authorized, can they reach another user's resource, can the input be hostile, should it be rate limited, is it expensive, does it need an audit record.

For every tool the agent can call: is it allowed, who authorized it, what is its risk level, what are its resource limits, what happens when it fails.

**An LLM never enforces anything.** Not permissions, not authorization, not limits, not verdicts. Enforcement is deterministic Python or a database constraint.

Treat as untrusted: datasets, uploaded documents, tool output, model output, anything from the network.

---

## 10. Do not build

Kubernetes · Kafka · microservices · service mesh · multi-region · a dedicated vector DB · enterprise SSO · AutoML · an MLflow replacement · a model registry.

Before adding any component, answer: *what requirement does this solve today?* If the answer is "it might be useful later," don't.

---

## 11. The learning loop — every session ends with this

This is not optional and it is not filler. It is half the point of the project.

**At the end of every build session:**

1. Explain in a few sentences what was built and why it exists.
2. Ask Sri **exactly 5 questions**. Never more — 20 questions is a test, not learning.
   - **3 questions** about what was just built, answerable by reading the code on disk.
   - **2 questions from earlier phases** (spaced repetition). Pull from `docs/learning/`, favouring topics last asked 2+ sessions ago. This is the part that stops week-2 knowledge evaporating by week 9.
3. Wait for his answers. Do not answer them yourself in the same message.
4. Grade honestly: what was right, what was wrong, what was missing. Give the full answer for anything he missed.
5. Append the questions, his answers and the corrections to `docs/learning/phase-NN-<topic>.md`.

**Rules for the questions:**

- Never abstract. Every question must trace to a line of code or a design decision in this repo. If you cannot name the file it comes from, it is the wrong question.
- Frame them the way an interviewer would: "why did you..." and "what happens when..." rather than "define X."
- Lean toward realistic interview pressure, not just interview *phrasing* (Sri, 2026-09-09): prefer a concrete scenario or incident over a flat recall question, even when both trace to the same line of code — "the container OOMs mid-request holding a row lock — what happens to that lock?" beats "why do we use row locking here?". Where the code supports it, frame the question the way a real interviewer's follow-up would land after a first answer, not just as the opening question.
- Match his level. He is strong on SQL and ML, weak on distributed-systems failure modes. Ramp difficulty; do not open with the hardest thing you know.
- When he gets something right, say so in one line and move on. When he gets it wrong, give the full answer with a worked example — a timeline, a code path, a concrete failure.

**Format for `docs/learning/`:** each entry gets Concept → Where it appears in this project → Interview answer (2–4 sentences he could say aloud) → Common mistakes → Related questions. These files are his revision notes; write them so they are useful cold, six weeks later.

---

## 12. Status

**Phase 0 — complete.**

Done: scope cut, 12-week plan, HLD, data model + DDL, threat model, ADRs 001–010,
and the full repo scaffold — module layout, `pyproject.toml`
(uv/ruff/mypy/pytest/pre-commit), `import-linter` contract, `docker-compose.yml`
(postgres, redis, minio), Alembic init, GitHub Actions CI, the synthetic churn
dataset with planted temporal leakage, and the end-to-end golden-path
acceptance test — which is red on purpose and **stays red until V1 is done**
(see `PROGRESS.md` for what each of these actually is).

**Phase 1 (week 1) — complete.** FastAPI app factory, pydantic-settings config,
structured JSON logging with correlation IDs, sync SQLAlchemy engine + pooling,
typed error model mapped to HTTP at the edge, `/healthz` + `/readyz`, Alembic
migration 0001, and testcontainers-backed integration tests. Decided this week:
**sync SQLAlchemy everywhere** (not async, not hybrid) — see `PROGRESS.md`.

**Phase 2 (week 2) — complete.** argon2id passwords, HS256 access tokens, opaque
refresh tokens with rotation and reuse detection, migration 0002, a minimal
`projects` resource, and `tests/security/` as a first-class package. Decided
this week: **identity is loaded from the database on every request**, not read
from JWT claims, so revocation is immediate.

**Phase 3 (week 3) — complete.** Dataset upload with first-chunk content
validation, streaming single-pass upload to MinIO with hashing and size capping,
migration 0003, content-addressed immutable `dataset_versions`, append-only
versioning, and atomic Redis rate limiting via a Lua script.

**Phase 4 (week 4) — complete.** Deterministic, target-agnostic dataset
profiling (`ml/profiling.py`), the `Finding` model and migration 0004
(`dataset_profiles` UNIQUE per version, `dataset_findings` with
`detector_version`), the week-8 job-handler body in `application/profiling.py`,
and a Redis read-through profile cache that needs no invalidation because the
underlying row is immutable. Decided this week: **parse untrusted CSVs
in-process behind hard caps, isolate in week 9** — residual risk recorded as
`threat-model.md` §90.1.

**Phase 5 (week 5) — complete.** Four leakage detectors behind a registry
(`ml/leakage.py`), deterministic mutual information with an analytic noise
floor (`ml/association.py`), date-column inference (`ml/columns.py`, profiler
bumped to 1.1.0), `ProblemSpec` plus its deterministic validation
(`domain/problem_spec.py`), a 12-dataset labelled suite that is half clean on
purpose, and a CI gate on measured precision/recall. Measured: recall 1.000 on
every detector, overall precision 0.857. Decided this week: **build
`ProblemSpec` before the LLM that fills it**, and **gate CI at
measured-minus-margin** rather than on aspirational targets.

**Phase 6 (week 6) — complete.** The declarative `PlanSpec`
(`domain/plan_spec.py`), the model allow-list resolved by a factory and never
by `importlib` (`domain/model_registry.py`), deterministic plan validation
(`domain/plan_validation.py`) where a critical leakage finding becomes a hard
gate, the `LLMPort` and a scripted stub adapter, the Planner node with
reprompt-once-then-fail, migration 0005 with the approval CHECKs and the
immutability trigger, and `POST /api/v1/plans/{id}/approve`. Decided this week:
**port plus stub only** until a provider can actually be verified, and **one
schema covering classification and regression**, kept honest by a coverage test
rather than by a promise. Profiler bumped to 1.2.0 (class balance for
numerically-coded targets). `data-model.md` §3.3's approval constraint was
corrected — as specified it would have erased the approver when a plan was
superseded.

**Phase 7 (week 7) — complete.** The LangGraph investigation graph
(`agents/graph.py`, `agents/nodes.py`), a fully-serializable Pydantic state
object holding only ids (`agents/state.py`), the Postgres checkpointer with
its own connection pool, migration 0006 (LangGraph's four tables under
Alembic's ownership, plus `executions`), and start/resume in
`agents/runner.py`. **The approval pause works across processes**: verified by
a test that resumes from a real subprocess, and end to end against the churn
dataset in two separate OS processes. Decided this week: **Alembic owns the
checkpointer DDL** so `setup()` never runs in production, and **the queue stays
in week 8** with a script standing in for the worker. A sixth import-linter
contract keeps LangGraph inside `agents/` — it caught the runner, which had
been written in `application/`.

**Phase 8 (week 8) — complete.** The `jobs` table and migration 0007, the
`SELECT ... FOR UPDATE SKIP LOCKED` claim query with partial indexes, leases
with a heartbeat thread and a reaper, deterministic retry/backoff with full
jitter, cooperative cancellation, the `app.worker` process (ADR-001's second
process), three handlers behind an allow-listed registry, and a seventh
import-linter contract keeping the worker an entry point nothing imports.
`POST /datasets` and `POST /plans/{id}/approve` both return **202** now, and
`hld.md` §4.4's third write commits alongside the plan and the execution.
Decided this week: **one job at a time per process** (the work is CPU-bound,
so threads buy nothing under the GIL), **cooperative cancellation** until
week 9's sandbox makes a hard kill safe, and **the queue retries
infrastructure failures only** — a handler that recorded a domain failure
returns normally, because retrying it would re-bill the same LLM calls to
reach the same conclusion. `data-model.md` §3.7 was corrected twice: the
cancellation statuses belong on the job, and the idempotency index must be
partial or a key becomes single-use forever.

**Phase 9 (week 9) — complete.** The sandbox (ADR-005) and the experiment
executor. `ml/training.py` turns a `PlanSpec` into fitted models and per-fold
metrics with no `importlib` anywhere; `sandbox/runner.py` runs inside the
container and `sandbox/launcher.py` outside it; `deploy/sandbox.Dockerfile`
installs only pandas/numpy/scikit-learn/pydantic and copies only `domain/`,
`ml/` and `sandbox/`, so a forbidden import fails the **build**. Migration
0008 adds `experiments`, `experiment_runs` and `metrics` — per-fold rows,
because week 11 judges an improvement against variance. `execute_plan` now
trains without the interrupt boundary moving. Decided this week: **one
container per experiment** (folds inside), **our own runner in the image**
(so the training path is unit-testable and `PlanSpec` is not re-parsed),
**close §90.1** — CSV parsing now happens inside the sandbox — and **write
metrics only**, leaving `artifact_uri` NULL because nothing reads a model back
and a stored model is a pickle. Approving a candidate also runs its baseline:
a number with no floor beneath it is the failure this product exists to
prevent. Two more import contracts (scikit-learn confined to `ml/` and
`sandbox/`; the runner reaches nothing with credentials). `threat-model.md`
§90.1 is **closed**; §95 records the Docker socket as root-equivalent, with a
closing condition. Found this week: **`value = value` does not detect NaN in
Postgres** (it defines NaN as equal to itself for B-tree ordering), and
timeout detection was broken on Windows because the SDK wraps the timeout in a
`ConnectionError`.

**Next:** week 10 — evidence, claims, provenance and the `claim ↔ evidence`
graph modelled relationally (`data-model.md` §3.5): turning week 9's metrics
into evidence rows that cite the dataset version, execution and experiment
that produced them. That is what week 11's Skeptic reasons over.

Plan and weekly breakdown: `00 scope and plan.md` (repo root).

---

## 13. Document map

```
CONTEXT.md                          original master specification (repo root)
00 scope and plan.md                scope cut, 12-week plan, spec review (repo root)
docs/
  architecture/hld.md               components, golden path, node table, failure modes
  architecture/data-model.md        domain model, full DDL, index strategy
  security/threat-model.md          trust boundaries, STRIDE, security test suite
  decisions/                        ADRs 001–011
  learning/                         interview notes — grows every session
```

---

## 14. One-line summary

Build it properly, explain it honestly, measure before claiming, never let the model decide anything that matters — and make sure Sri can defend every line of it.
