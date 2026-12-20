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
- **Improving (phase 14 quiz, 2026-09-28):** idempotency vs. at-least-once delivery, owner-guarded writes, exception masking in `finally`, transaction scoping for audit writes — answered correctly and with the right trade-offs.
- **Gaps:** the *mechanism* of failure, as opposed to the reasoning about it — e.g. believed a slow LLM call pauses the heartbeat, when the heartbeat is a separate thread and I/O releases the GIL (a lease is lost to a frozen process, not a slow call); process vs thread trade-offs, the GIL, production security patterns.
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
| **Execution** | **Declarative `PlanSpec` JSON. No LLM code generation, ever.** (Partly superseded: user-supplied code may run, but only in the audit's trace run — ADR-016. LLM-written code still never runs.) | 003, 016 |
| Queue               | Postgres`SELECT ... FOR UPDATE SKIP LOCKED`. Redis is rate-limit + cache **only**                               | 004 |
| Sandbox             | One Docker container per run:`--network=none`, memory/cpu/pids limits, read-only rootfs, non-root, `--cap-drop=ALL` | 005 |
| Orchestration       | LangGraph + Postgres checkpointer                                                                                       | 006 |
| Object storage      | MinIO locally, S3-compatible in production                                                                              | 007 |
| Auth                | Access JWT in memory (~15 min) + rotating refresh cookie, hashed at rest, with**reuse detection**                 | 008 |
| MCP                 | Not in V1.`ToolGateway` + `PolicyEngine` instead, deliberately MCP-shaped                                           | 009 |
| LLM                 | Provider-agnostic`LLMPort`. **Ollama is the reference path; hosted is an optional accelerator; the default is `stub`, which fails loud** | 010, 012 |
| DB access           | **Sync SQLAlchemy in both processes.**`def` endpoints run in FastAPI's threadpool                                | 011 |
| Frontend            | Minimal React + Vite + TS, built week 12                                                                                | —  |
| Out of V1           | RAG/pgvector, Kafka, Kubernetes, microservices, deep learning, read replicas                                            | —  |
| **Pivot**           | **Audit the user's own pipeline** (`edml audit notebook.ipynb`) instead of training on an uploaded CSV                  | 013 |
| Audit method        | Capture and reconstruct; never rewrite user code; fidelity replay within 0.005 or UNVERIFIABLE                          | 014, 024 |
| Audit trust model   | Per-mode trust; capture artifacts are unpickled **only inside a sandbox**, never in a parent process                    | 015 |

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

**Frozen until the week-6 gate of `02 transition MVP plan.md`** (ADR-013), because no audit requirement needs them today: OpenTelemetry and Jaeger, the orphaned-object sweeper, `ToolGateway` / `PolicyEngine`, load testing, the Trust Report and share links, and any new server-side feature. They are not cancelled; `01 roadmap.md` lists each as deferred with its reason. The audit core (`src/app/audit/`) must not import a database.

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

**CURRENT FOCUS (from 2026-12-20): serving — Sri's choice.** Benchmark rounds are paused (ADR-030 to 035 agree; another sample would not change the conclusion). Make edml installable, usable and demonstrable, in the order of `docs/backlog.md`, which also holds everything set aside. Done so far: the ADR-035 follow-ups (entry points needing arguments are skipped; `tabulate`/`openpyxl`/`fastparquet` in both images; a repository's own `app` package is merged with edml's), three bugs found by installing edml and auditing from outside the repository (staging copied a whole `.venv` and stalled for 10+ minutes, now 28 s; LangGraph serializer warnings flooded the terminal; a missing image became a verdict instead of an error), and **`edml setup` (ADR-036)**, which builds both sandbox images from the installed package and publishes nothing, verified in a fresh venv with the images removed. Next: the README walkthrough, then a fast duplicate pre-check.

~~CURRENT FOCUS (from 2026-12-17): none chosen~~ (superseded 2026-12-20) — the week-6 gate now PASSES (ADR-028). Clauses 1–2 passed in ADR-023 (correction error 16.4x lower than the frontier baseline; bias +0.0010). Clause 3 failed twice on representative samples (ADR-023's 12 tutorials; the Kaggle pilot, 0 INFLATED in 11), then was met on ADR-026's pre-registered sample, **pre-screened for resampling before the split**: 3 verified INFLATED in 16 audited (drops 0.063, 0.047, 0.039, each CI excluding zero; `docs/benchmark/kaggle-smote-sample.md`). Always quote it with its bias: it shows edml verifies a real inflation, not how common one is, and two of the three depended on fixes made after the notebooks were seen (ADR-027's legacy trace image among them). Passing makes "continue the audit product" one option; **the next destination is still Sri's decision — do not default into one.** A frozen-code replication on recent notebooks (ADR-029, 2026-12-19) found the leak in only 1 of 269 and verified it only after fixing an edml bug (parallel work under the hooks), so it adds evidence about practice and robustness, not a fourth count. A static scan of GitHub code (ADR-030, 2026-12-20) found **no agent excess**: hand-verified, 4/300 agent-marked files vs 3/300 recent human files fit a transformer before the split, 0 vs 0 resample before it, and both far below 2019–22 code; the founding "agents chase the metric" assumption is not supported for textbook leaks (`docs/benchmark/agent-code-scan.md`). The raw scan said 4x — the scanner misread agent-style classes and Pipelines, so measure a scanner's precision per group before comparing groups. ADR-031 (four non-textbook patterns) agreed: agent 3, recent human 5, 2019–22 12 verified per 300. ADR-032 audited GitHub code with its committed data (31 cases, 4 in parallel): the one real pattern was **duplicate rows across a random split** (hotel 0.851→0.799 agent-marked; heart.csv 1.00→0.81), invisible to any code scan; it found and fixed two edml bugs (a low-cardinality duplicate false positive; staging that silently dropped a file over budget). Agent code is rarely a runnable single file (120/300 read no data), so file-level audits cannot judge agents (`docs/benchmark/github-audit.md`). ADR-033 added `--root` (a filtered, read-only snapshot of the whole repository in the sandbox), and ADR-034 used it to audit one pre-registered entry point per repository (40 per group): **68% of agent-marked repositories hold no runnable pipeline at all** (51% recent human, 26% 2019–22); verified INFLATED agent 1, recent 0, older 0, again duplicate hotel bookings (0.852→0.781); 13 TRUSTWORTHY all correct. No agent excess in leakage; agent code is less auditable. The run found two edml gaps (a repository's own `app/` shadowing edml; repository classes unimportable at unpickle), stopped at 17/120, fixed, and re-ran all 120 (`docs/benchmark/entry-audit.md`). ADR-035 (Sri: "models are also a kind of pipeline") follows the caller: `app/audit/entry_points.py` finds the file whose own code reaches a `.fit` through the repository's imports and functions, and `edml audit FOLDER --docker` uses it. Agent repositories with an entry point rose 64→105 of 220; 79 of those train through a function call, against 16 of 145 in 2019–22 code. Auditable agent cases rose 3→5, recent human 7→12; still 1 inflation per 40 in both A and B (already-verified duplicate cases), 19 TRUSTWORTHY all correct (`docs/benchmark/caller-audit.md`). Scores printed only via `classification_report` are now claims. The measured backlog if it continues: ADR-028's 12 UNVERIFIABLE reasons. The paragraph below is the record of the MVP's focus, not live direction.

~~CURRENT FOCUS (from 2026-11-23)~~ **(superseded 2026-12-17) The transition MVP — `02 transition MVP plan.md`.** Six weeks to turn this into `edml audit notebook.ipynb`: run the user's own pipeline, rerun it with each suspected problem fixed, report the measured score change. Work happens on branch `pivot/audit-mvp`, starting with Week 0 (ADRs 013–016, `src/app/audit/` plus its import-linter contract, six golden fixture notebooks, a red acceptance test). A decision gate at the end of week 6 decides whether to continue or to reuse the core elsewhere. **`01 roadmap.md`'s priorities are superseded until that gate**; what it left open is on its Deferred list. The platform below (phases 0–15) is unchanged and still works; it is wired to the audit core only after the gate. Week 0 also fixed pool exhaustion: `sqlalchemy.exc.TimeoutError` is now a 503 with `Retry-After`, not a 500. The per-audit LLM token budget is scheduled for MVP week 4, inside `LLMPort`. Do not treat anything in the phase log below as current priorities.

---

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

**Phase 10 (week 10) — complete.** The evidence graph (`data-model.md` §3.5):
`domain/evidence.py` (pure derivation, stdlib statistics only), migration 0009
(`evidence`, `claims`, `claim_evidence`, with the composite FK to
`investigations (id, project_id)`), `application/evidence.py`, the
`collect_evidence` node — added as one node and one edge on the existing graph
— and two read-only endpoints with their authorization tests. Decided this
week: **claims come from the planner's own rationale, and the
SUPPORTS/CONTRADICTS relation is computed** from the signed delta and the
registry's `greater_is_better` — the claim is prose, the edge is arithmetic —
and **four evidence kinds** including `DATASET_PROFILE`, so week 11's
class-balance check has something to cite. Idempotency is by `derivation_key`,
not by execution: the execution-scoped version was a bug, because a failed
execution writes no execution-scoped rows and week 11's rerun re-derives the
same leakage keys. Folds are paired by `fold_index`, never by position. A
week-6 gap surfaced: `PlannerOutcome.rationale` was never set, so every
`plan_versions.rationale` was NULL — the planner now asks for one per plan and
`_split_rationale` strips it **before** `PlanSpec.model_validate`, keeping
prose out of the contract the sandbox executes.

**Phase 11 (week 11) — complete.** The Skeptic and the Decision engine —
`00 scope and plan.md`'s own finish line: "Skeptic check registry + verdict
policy + Decision engine → golden-path test goes green," and it does, against
real Postgres, MinIO and a sandboxed training run. `domain/significance.py`
(a hand-rolled exact paired t-test — the regularized incomplete beta via a
continued fraction, checked against five rows of a printed t-table, not
scipy, following `ml/association.py`'s own precedent for the same trade-off),
`domain/skeptic.py` (eight checks behind a registry, `decide_verdict` as a
pure function of `SkepticFinding` objects and nothing else), `domain/decision.py`
(`recommendation`/`confidence` computed from the verdict, never asked of the
model), migration 0011 (`skeptic_reports`, `decisions`), three new graph
nodes and the graph's first **loop** (`skeptic` → `revise_plan` →
`await_approval`, bounded by `_route_after_skeptic`, the only place
`revisions < 2` is checked), and two read endpoints. Decided this week:
**claims, checks and citations never share an author** — no
`evidence_agent`, and every LLM-proposed evidence citation is validated
against the investigation's real evidence before it is trusted
(threat-model.md §166's `test_hallucinated_evidence_id_rejected`, by name).
Corrected mid-build: `_paired_deltas` keyed folds by `fold_index` alone, so
fold 0 of a 3-way split and fold 0 of a 5-way split — no pairing relationship
at all — would be differenced anyway; `_same_split` now checks the stored
`validation_spec` first. The golden-path test corrects its own week-0
assumption too: a critically-leaking column is blocked before execution, so
it is proven caught at `dataset_findings`, never at the Skeptic.

**Phase 12 (week 12) — complete bar the demo recording.** Prometheus metrics
(route-template labels, not raw paths), a provisioned Grafana dashboard,
`deploy/app.Dockerfile`, `docker-compose.prod.yml` behind Caddy, the React
frontend, `README.md`, `LICENSE`, and the load-test matrix. Two **real**
`LLMPort` adapters — Ollama and any OpenAI-compatible provider — which
verified ADR-010's port for the first time and **falsified its premise**: the
3B local model's failure was a prompt defect (prose rules, no worked example
of the JSON shape), not a capability ceiling. ADR-012 amends it: **Ollama is
the reference path, hosted is an accelerator, the default stays `stub` and
fails loud.** The load test found the real ceiling and it was **not** the one
ADR-011 predicted: p95 27ms at 100 users, collapse at 250 with
`QueuePool limit of size 5 overflow 5 reached` — the 10-connection database
pool, not the 40-thread threadpool. ADR-011 said "including if we turn out to
be wrong", and it was. Measuring client *and* server side mattered: client
p99 ~2000ms against a server-side 37ms, so a client-only test would have sent
someone hunting a bug that was never in the API. Found and fixed this week:
`DatasetVersionResponse` never returned the version id (no client could reach
`POST /investigations` at all), two missing list endpoints, an unreachable
Caddy `respond` (Caddy orders directives by its own precedence, not file
order), a prod compose that never created the MinIO bucket, and a
containerised worker that could not launch sandboxes (Docker-outside-of-Docker
path translation, plus a non-root uid that could not write to a default-mode
output dir). Left open deliberately: pool exhaustion still surfaces as a 500
where it should be a 503.

**Phase 12.5 — the leakage detectors were never wired up.**
`LeakageService.detect()` had **no caller in `src/`**: it ran only from tests
that call it by hand as setup, so `leakage_summary()` returned empty for every
real investigation, the leakage gate never fired in production, and
`investigate_dataset` logged `critical: 0` for every dataset — including one
with planted leakage. Week 5's measured recall of 1.000 was real and entirely
disconnected. Fixed with a `detect_leakage` job that runs the detectors and
**chains the graph job in the same transaction** (either both land or
neither), migration `f3b81d0c92a5` for the `jobs_type_check` allow-list, and
the CSV parse moved **into the sandbox** — wiring it up without that would
have falsified `threat-model.md` §90, true until now only because the path was
dead. Verified live through a real container: `LEAKAGE_TARGET_DUPLICATE` and
`LEAKAGE_TEMPORAL` on a real upload, `critical: 2` where it was always 0.
**The lesson worth keeping: the golden-path test proved the detectors work and
proved the gate blocks a leaking plan, while never asking who calls the
detectors — both halves true, the seam between them untested.**

**Phase 13 — complete.** Engineer Override (`01 roadmap.md` §4):
`POST /api/v1/plans/{id}/revise`, so a human can redirect a `PROPOSED` plan
before ever approving it, not only Approve or Reject it. It enqueues a
`revise_plan` job — no LLM call inside the request — handled outside the
graph entirely by `PlanService.apply_human_revision`, built from the same
`agents.composition.plan_service_factory` the graph's own planner uses, with
no checkpointer opened. Migration `cc7bde459453` adds
`investigations.human_revision_count`, D3's own `CHECK (<= 2)` budget,
separate from the Skeptic's `revision_count` — the two were never the same
resource. Decided this week: **candidates only, not the baseline** — revising
a baseline into the non-baseline replacement every other revision path here
must produce would make `ExecutionService._find_baseline` silently fall back
to the just-superseded original, reviving a plan the human explicitly
replaced. The gate still wins: a human-requested revision runs through
`generate_revision` → `validate_plan`, identically to a Skeptic-triggered
one, with the human's own text folded into a synthetic finding and sanitised
exactly as dataset column names are — a user is not an authority either.
Found and fixed in the same file this week already touched: neither planner
prompt ever actually instructed the model to emit a `rationale` field despite
week 10's entry claiming otherwise, so it had been coming back empty; both
prompts and their worked examples now include it, framed as "what changed,
why, and the trade-off" for a human-initiated revision. A second gap, found
by the end-of-session quiz rather than review: `apply_human_revision` checked
`PROPOSED` once, before the slow `generate_revision` call, not again before
the write — a worker whose lease was reaped and redelivered mid-call could
finish late and insert a superfluous second `PROPOSED` version, uncaught by
either the version-uniqueness or the revision-count constraint, since
neither's condition actually fires in that race. Fixed with a second status
check immediately before the write. `docs/learning/phase-13-engineer-override.md`.

**Phase 14 — complete.** `agent_runs` and `audit_logs` (migration
`d7a2e5f1c083`), `GET /investigations/{id}/runs`, LLM Prometheus metrics, and
a Cost & timing panel. Decided this week: **meter at the `LLMPort`
boundary** (`agents/metering.py`), because usage reached the database only
when the planner *succeeded* — rejected attempts and both narration calls
were never costed; **one row per node execution, in its own transaction,
deliberately not idempotent** (a ledger records every paid attempt); and
**audit SUCCESS in the change's transaction, DENIED committed alone before
the 404**. Store tokens, not money: cost is priced at read time and an
unpriced model is `null`, never `$0`. Found building it: a login timing
oracle the first version introduced, and SQLAlchemy flushing `audit_logs`
before `users` because no `relationship()` declared the FK. The trigger that
makes `audit_logs` append-only does not stop the table owner —
`threat-model.md` §96. The LLM budget is still not built.

**Phase 15 (part 1) — complete; tracing not started.** `GET /jobs/{id}`,
`GET`/`POST .../cancel` on executions, `PATCH`/`DELETE /projects/{id}`,
`GET /datasets/{id}`. Decided this week: a job has no owner column, so
`JobReadService` dispatches ownership per job type, guarded by a coverage
test against `JOB_TYPES`; `DELETE /projects/{id}` is a **soft** delete —
found while designing it that `projects.deleted_at` and its partial index
already existed, unwritten since week 2/3, which changed the plan already
agreed with Sri from "hard delete, refuse if non-empty" to soft delete once
he saw the corrected facts. Two real bugs found by this week's own tests:
`ExecutionReadService.request_cancellation` had no `UnitOfWork` and silently
committed nothing; `api/errors.py` turned any `ValueError`-raising
`@model_validator` into a `500` because `json.dumps` cannot serialize the
raw exception `errors()` carries, fixed once for every route with
`pydantic_core.to_jsonable_python`. Also corrected: `01 roadmap.md` §1 still
listed week 13's Engineer Override as an open gap.

Plan and weekly breakdown for weeks 0–12: `00 scope and plan.md` (repo root).
**Current plan: `02 transition MVP plan.md` (repo root).** `01 roadmap.md`
records the verified gaps of the platform and the five decisions D1–D5; its
priorities are superseded until the week-6 gate, and its open items are on
the Deferred list at its top.

---

## 13. Document map

```
CONTEXT.md                          original master specification (repo root)
00 scope and plan.md                scope cut, 12-week plan, spec review (repo root)
01 roadmap.md                       weeks 12–17, verified gaps, decisions D1–D5 (repo root) — SUPERSEDED until the week-6 gate
02 transition MVP plan.md           CURRENT: the audit pivot, week-by-week, gates, benchmark (repo root)
docs/
  architecture/hld.md               components, golden path, node table, failure modes
  architecture/data-model.md        domain model, full DDL, index strategy
  security/threat-model.md          trust boundaries, STRIDE, security test suite
  decisions/                        ADRs 001–036
  backlog.md                        what is set aside while the focus is serving
  benchmark/                        every measured benchmark, with its pre-registration ADR
  learning/                         interview notes — grows every session
```

---

## 14. One-line summary

Build it properly, explain it honestly, measure before claiming, never let the model decide anything that matters — and make sure Sri can defend every line of it.
