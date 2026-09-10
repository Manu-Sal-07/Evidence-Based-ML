
# Phase 0 / Session A — Scope Cut, Plan, and Spec Review

**Status:** draft, pending Sri's decisions D1–D4
**Date:** 2026-09-06
**Constraints agreed:** ~20–25 hrs/week, V1 demo in 3 months, code lives in a local git repo, compressed Phase 0 then build.

---

## 1. The honest budget

12 weeks × ~22 hrs = **~260 engineering hours**, and some of that goes to reading, debugging environment problems, and rework.

`Context.md` as written — 20 phases, MCP servers, RAG with pgvector, React+TypeScript SPA, full OpenTelemetry/Prometheus/Grafana, load testing to 1000 users, sandbox isolation, six agents — is realistically **600–800 hours** of work for one person. Roughly 3× over budget.

So the first real engineering act on this project is not writing code. It is **cutting scope without losing the story**.

The rule I am using to cut: *Context.md §107 — does this help the user make a better ML decision, execute it safely, verify the result, or understand why?* Anything that only demonstrates that you know a technology gets cut and replaced with an ADR explaining when you would adopt it. **An ADR that says "we considered MCP, here is exactly when it pays for itself, we did not need it at our scale" is worth more in an interview than a half-working MCP server.** That is the single most important idea in this document.

---

## 2. V1 scope

### In (the spine)

| Capability                                                                                   | Why it survives the cut                                                               |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Auth, RBAC, resource-level authorization                                                     | The IDOR story is a guaranteed interview topic and it is cheap.                       |
| Projects, datasets, dataset versions, object storage                                         | Needed for provenance, which the whole product rests on.                              |
| Deterministic dataset profiling                                                              | Core value, no LLM risk.                                                              |
| Leakage detection                                                                            | The differentiator. This is the feature people remember.                              |
| AI evaluation harness + synthetic dataset suite                                              | Without it you cannot tell whether a change to leakage detection helped or hurt.      |
| Plan domain: versioning, immutability, approval                                              | The human-in-the-loop story.                                                          |
| Planner agent (LLM) with schema-validated structured output                                  | The one place an LLM genuinely earns its place.                                       |
| LangGraph orchestration with a real interrupt/resume across processes                        | Hardest integration; also the most impressive.                                        |
| Job queue, workers, idempotency, cancellation, execution lifecycle                           | Distributed-systems learning, and it is required — training cannot run in a request. |
| Sandboxed execution with CPU/memory/time/network limits                                      | OS fundamentals made concrete.                                                        |
| Experiment executor: baseline + candidates + metrics + artifacts                             | Otherwise there is nothing to be skeptical about.                                     |
| Evidence, claims, provenance graph                                                           | The product's spine.                                                                  |
| Skeptic (deterministic checks + LLM narration)                                               | The differentiator.                                                                   |
| Decision engine                                                                              | Closes the loop.                                                                      |
| Structured logs, Prometheus metrics, one Grafana dashboard, OTel traces on the critical path | Cheap with auto-instrumentation, high signal.                                         |
| Minimal UI over the whole flow                                                               | Without a UI there is no demo, and without a demo there is no story.                  |
| CI, tests, README, ADRs, LICENSE, one-command`docker compose up`                           | This is what makes it read as production/OSS rather than a course project.            |

### Out of V1 (deliberately, with an ADR each)

- **MCP servers.** Direct function calls behind a `ToolGateway` + `PolicyEngine` give you the same authorization learning with none of the transport overhead. ADR-005 records the boundary at which MCP starts paying: when a tool needs to be reused by a client you do not control. *Optional week 13 bonus: wrap the existing dataset tools in one MCP server — a two-day job once the gateway exists, because the gateway already forces the right shape.*
- **RAG / pgvector.** It does not touch the core loop. §22 of Context.md admits this. Post-V1.
- **Kafka, Kubernetes, microservices, service mesh, read replicas, multi-region.** ADRs only.
- **PyTorch / deep learning models.** Tabular + trees is the correct answer for the datasets in scope, and saying so *with a reason* is a better interview answer than having an unnecessary MLP in the repo.
- **Load testing to 1000 users.** We benchmark honestly at 10/50/100/250 and report real p50/p95/p99 with the bottleneck identified. A truthful "we saturated at N because of DB connection pool exhaustion, here is the flame graph" beats a fabricated 1000-user claim, and interviewers can smell the difference.

---

## 3. Where Context.md is wrong or dangerous

These are the corrections I would push back on if I were the senior engineer on this project.

### 3.1 The "six agents" framing will not survive cross-examination

Four of the six "agents" — Data Investigator, Evidence, Skeptic, Decision — are, if built correctly, **deterministic services with a thin LLM narration layer**. Only the Planner is genuinely an LLM making an open-ended judgement.

If you present six agents and an interviewer asks *"what makes the Evidence Agent an agent rather than a function that writes rows?"*, there is no good answer, and the whole system starts to look like LLM theatre.

**Correction:** keep the six names in the product narrative, but in the code and in the HLD label every graph node as `LLM_NODE` or `DETERMINISTIC_NODE`. Then the honest, strong answer becomes: *"We call them agents because each is an independently-scoped role in the graph, but we deliberately minimised LLM surface area — only two nodes call a model, and both have schema-validated output. Everything a wrong answer could corrupt is computed in Python."* That is a senior-sounding answer. The current framing is a junior-sounding one.

This is not a scope change. It costs nothing and it makes the project defensible.

### 3.2 The Skeptic must not choose its own verdict

Context.md §35 implies the Skeptic Agent produces `SUPPORTED / WEAKLY_SUPPORTED / UNSUPPORTED / CONTRADICTED`. If an LLM picks the verdict, the verdict is unreliable in exactly the situations the product exists for — and the product's entire claim is *"you can trust this system's skepticism."*

**Correction:**

```
Check registry (deterministic)        → List[Finding(severity, code, evidence_ref)]
Verdict policy (deterministic rules)  → Verdict
LLM                                   → prose explanation of findings + verdict
```

Each check is a class implementing one interface (`SkepticCheck.run(ctx) -> list[Finding]`) — baseline present, metric appropriate for class balance, validation strategy matches temporal structure, fold variance vs claimed delta, significance test, train/test duplicate overlap, leakage findings unresolved. Adding a check must not require modifying the Skeptic (Open/Closed, and a real use of it rather than a decorative one).

Bonus: this makes the Skeptic **unit-testable**, which §83 demands and which an LLM verdict makes impossible.

### 3.3 The biggest unmade decision: does an LLM write code at all?

Context.md §18 correctly says generated code must not run in the API server. But it never asks the prior question: *should the system execute LLM-generated code at all?*

Two coherent designs — this is decision **D1** below, and it changes the schema, the sandbox, the threat model, and the ADRs. It is the right first decision.

### 3.4 The evaluation harness is scheduled far too late

§85 puts controlled test datasets near the end. But leakage detection is a **classifier with precision and recall**. Build it without a labelled suite and every subsequent change is a guess. Move it to week 5, immediately beside leakage detection. Twelve synthetic datasets with known planted defects is a day of work and it converts the entire rest of the project from vibes into measurement — which is, note, the exact thesis of the product you are building.

### 3.5 The flagship demo needs a dataset that does not exist yet

§98's demo requires a churn dataset with genuine temporal leakage that produces PR-AUC 0.89 → 0.68. That dataset must be **constructed**, and the numbers must actually come out. If that does not work, the project has no story regardless of code quality.

**Correction:** week 0, build the demo dataset and write the end-to-end acceptance test that asserts the whole golden path. It stays red for twelve weeks and turns green exactly when V1 is done. That is your definition of done, executable.

### 3.6 Missing entirely: LLM cost and failure control

Nothing in the spec covers token budgets per investigation, model tiering, response caching, or what happens when the provider returns a 429 or malformed JSON. This is a real production concern and a very common interview question for AI engineering roles. Add: a per-investigation token/cost budget enforced in the tool gateway, cheap model for classification and strong model for planning/skepticism, retry with backoff, and a documented degraded mode — deterministic profiling and leakage detection must keep working with the LLM entirely offline.

That last property is worth stating loudly: **the product still delivers value with zero LLM access.** Very few "AI projects" can say that.

### 3.7 Smaller notes

- Hand-rolled JWT refresh needs **rotation with reuse detection** and hashed refresh tokens at rest, or it is a vulnerability you built on purpose. If we do it, we do it properly and write the security test.
- Rate limiting must be **atomic** — a read-then-write in Python is a race. Redis Lua script or `INCR` with expiry.
- "Plans are immutable once approved" needs enforcement at the DB level (status check + no-update trigger or an append-only version table), not just in application code.
- Idempotency keys need a **uniqueness constraint in Postgres**, not an application-level `if exists` check, which is a TOCTOU race under concurrent workers.

---

## 4. The 12-week plan

Ordering principle: **build the deterministic spine first, wrap it in the agent graph second.** The LLM layer is the part most likely to change and the least likely to break the rest.

| Week | Deliverable                                                                                                                           | CS-core theme                                              |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| 0    | PRD, HLD, ER + schema, threat model, ADRs 001–008, repo skeleton, CI, docker-compose, demo dataset, failing golden-path test         | —                                                         |
| 1    | FastAPI app, config, structured logging, Postgres + Alembic, error model, health/readiness, test infra                                | CN: HTTP semantics, connection pooling                     |
| 2    | Auth, RBAC, resource authorization, security tests (IDOR, expired/forged JWT)                                                         | Security, hashing                                          |
| 3    | Projects, datasets, upload validation, MinIO, versions + checksums, rate limiting                                                     | DBMS: transactions; CN: TLS, uploads                       |
| 4    | Deterministic profiling + findings model + caching                                                                                    | DBMS: indexes,`EXPLAIN ANALYZE`                          |
| 5    | Leakage detection +**synthetic eval suite + precision/recall report**                                                           | Statistics, evaluation                                     |
| 6    | Plan domain (versions, immutability, approval) + declarative experiment schema + Planner agent with validated structured output       | OOP: strategy/factory                                      |
| 7    | LangGraph skeleton, Postgres checkpointer, HITL interrupt + resume across processes                                                   | Distributed: state, serialization                          |
| 8    | Job queue, workers, idempotency, retries, cancellation, execution lifecycle                                                           | Distributed: at-least-once, TOCTOU; OS: processes, signals |
| 9    | Sandbox (limits, timeout, no network, non-root, read-only rootfs) + experiment executor + baseline + candidates + metrics + artifacts | OS: rlimits, namespaces, cgroups, SIGTERM/SIGKILL          |
| 10   | Evidence, claims, provenance graph, claim↔evidence relations                                                                         | DBMS: modelling a graph relationally                       |
| 11   | Skeptic check registry + verdict policy + Decision engine →**golden-path test goes green**                                     | —                                                         |
| 12   | UI, observability dashboard, honest load test, README + demo GIF, deploy                                                              | CN: load balancing, latency                                |

Slip buffer: weeks 7–9 are the risky ones. If we slip, week 12's UI shrinks, not the spine.

---

## 5. Open decisions (blocking)

- **D1 — Execution model:** LLM-generated code in a sandbox vs. declarative plan spec executed by fixed code.
- **D2 — Job queue:** Postgres `SKIP LOCKED` vs. Celery vs. arq/RQ.
- **D3 — UI:** minimal React SPA vs. Streamlit vs. API-only.
- **D4 — Repo location** on the local machine.

Answers get recorded as ADRs before any code is written.
