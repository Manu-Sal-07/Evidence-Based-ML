# Roadmap — Weeks 12 → 17

> ## ⚠ Superseded until the week-6 gate (2026-11-23)
>
> **The priorities in this document are paused.** `02 transition MVP plan.md`
> governs all work from 2026-11-23 until its week-6 decision gate, on branch
> `pivot/audit-mvp`. Nothing below is cancelled; it is **deferred**, and
> reconsidered only after the gate (continue → wire the audit core into the
> server; stop → the reusable core moves to the next idea).
>
> Closed items stay closed. What is still open is listed here, with the
> reason each is waiting:
>
> | Deferred item | Roadmap § | Why it waits |
> |---|---|---|
> | OpenTelemetry tracing, Jaeger, trace id in logs (15.1–15.3) | §6 | On the MVP plan's freeze list. No audit requirement needs it |
> | `ToolGateway` / `PolicyEngine` | §8, ADR-009 | On the freeze list. Authorization is correct but scattered; no audit requirement needs it centralised |
> | Orphaned-object sweeper | §1 | On the freeze list. Orphans are unreachable, so this is storage growth, not exposure |
> | Load-test results (`loadtest/locustfile.py` run) | §1 | Load testing is on the freeze list. The pool-exhaustion 500 was fixed separately (503 + `Retry-After`) |
> | Trust Report, shareable link (week 16) | §7 | The audit report (`edml_report.html`) replaces its purpose for the MVP. The share-token ADR is **unnumbered** — it was "ADR-013" here, but 013 is now the pivot; number it when it is built |
> | Demo recording | §1 | Replaced by the week-6 README demo GIF for the new flow |
> | Week 17 items: re-run leakage evaluation, MCP wrapper, RAG | §8 | MCP moves *into* the MVP (week 5, `audit_pipeline`). The rest is post-gate |
> | The per-audit LLM budget | §5 | **Not deferred — scheduled for MVP week 4**, built into `LLMPort` so the server path gets it too |
>
> The "Not building" list (§10) is unchanged.


Continues `00 scope and plan.md`, which planned weeks 0–12 and has been
delivered through week 11. This document covers what is left: the unfinished
half of week 12, the gaps that were promised in that scope cut and never
built, and four additions that exist to make the system *useful to someone
doing real work* rather than merely feature-complete.

**Every gap named here was verified against the codebase, not against
`PROGRESS.md`.** Where this document says something does not exist, it was
grepped for and is absent. That distinction matters: a progress log records
intent, and intent is exactly what drifts.

---

## 1. Where we actually stand

Weeks 0–11 are complete and verified running end to end — auth, datasets,
profiling, leakage detection, the plan domain, the Planner, LangGraph with a
cross-process interrupt, the job queue, the Docker sandbox, the experiment
executor, the evidence graph, the Skeptic, and the Decision engine. The
golden-path acceptance test is green against real Postgres, MinIO and a
sandboxed training run.

Week 12 is roughly 70% delivered: Prometheus metrics, a provisioned Grafana
dashboard, `deploy/app.Dockerfile`, `docker-compose.prod.yml` with a Caddy
reverse proxy, the React frontend, and — added in the same week, unplanned —
two **real** `LLMPort` adapters (Ollama and any OpenAI-compatible provider),
which is what finally proved ADR-010's port design against something other
than a stub.

### Verified gaps

| Gap | Status | Where it was promised |
|---|---|---|
| ~~Leakage detection is not wired into the live path~~ | **CLOSED 2026-09-22 (week 12.5).** Detection now runs as a `detect_leakage` job that chains the graph, with the parse moved inside the sandbox. Verified live: `LEAKAGE_TARGET_DUPLICATE` and `LEAKAGE_TEMPORAL` on a real upload through a real container, and `investigate_dataset` logging `critical: 2` where it logged `critical: 0` for its entire prior history | `CONTEXT.md` §27; `00 scope and plan.md` §2 |
| OpenTelemetry tracing | **Absent.** No `opentelemetry` dependency anywhere | `00 scope and plan.md` §2, "In (the spine)" |
| ~~`agent_runs` table~~ | **CLOSED 2026-09-28 (week 14).** One row per node execution, metered at the `LLMPort` boundary so rejected and failed calls are costed too | `CONTEXT.md` §51; ADR-010 says "usage recorded per node in `agent_runs`" |
| ~~`audit_logs` table~~ | **CLOSED 2026-09-28 (week 14).** Append-only by trigger; denials included | `CONTEXT.md` §51, §87 |
| ~~User-initiated plan revision~~ | **CLOSED (week 13).** `POST /plans/{id}/revise` — this row was never struck through when it closed; caught while auditing this table again in week 15 | `CONTEXT.md` §5, §38 |
| ~~`GET /api/v1/jobs/{job_id}`~~ | **CLOSED 2026-09-29 (week 15).** `JobReadService` resolves ownership per job type, since a job row carries no owner column of its own | Implied by §45's 202 contract |
| ~~`GET`/`POST` on executions~~ | **CLOSED 2026-09-29 (week 15).** `ExecutionReadService`, kept structurally separate from `ExecutionService.execute()` | `CONTEXT.md` §44 |
| ~~`PATCH`/`DELETE` projects, `GET` one dataset~~ | **CLOSED 2026-09-29 (week 15).** `DELETE` is soft (`projects.deleted_at`) | `CONTEXT.md` §44 |
| `ToolGateway` / `PolicyEngine` | **Absent as a module.** The security property holds via allow-lists, schema validation and deterministic gates — but not as one inspectable thing | ADR-009 |
| Orphaned-object sweeper | **Absent.** ADR-007 names a reconciliation job that deletes objects with no `dataset_versions` row; code comments said it "already sweeps". Nothing implements it. Found 2026-09-28 by the week-14 quiz. Orphans are unreachable (server-minted UUID keys), so this is storage growth, not exposure. Needs a safety window so an in-flight upload's object is never deleted before its row commits | ADR-007 |
| README, LICENSE, demo recording | **Absent** | `00 scope and plan.md` §2 |
| Load-test results | **Absent.** `loadtest/locustfile.py` exists and has never been run | `00 scope and plan.md` §2 |

### 1.1 The leakage detectors never run in the product

Found on 2026-09-22 while preparing the week-12 demo, by tracing what a real
upload actually triggers rather than by reading a progress log.

**The evidence, in three facts:**

1. `LeakageService.detect()` is called from `tests/integration/test_leakage_flow.py`
   and `tests/acceptance/test_golden_path.py`. **It has no caller in `src/`.**
2. The worker registers exactly three job types — `profile_dataset`,
   `run_investigation`, `resume_investigation`. There is no leakage job.
3. `agents/nodes.py::investigate_dataset` is explicit that it *reads* stored
   findings rather than running detectors: "The findings are written by …
   profiling and leakage jobs." The profiling job exists. The leakage job
   does not.

**What follows.** `application/plans.py::leakage_summary` counts only
findings whose code starts with `LEAKAGE_`, and those codes are produced
only by `ml/leakage.py`. In the live path nothing writes them, so
`leakage_summary()` returns empty every time, the leakage gate in plan
validation never fires, and `graph.investigate_dataset` logs
`critical: 0, warning: 0` for every dataset — including one with planted
leakage. Observed in every live run this session.

The structural profiler *does* write findings automatically
(`SUSPECTED_IDENTIFIER`, `HIGHLY_CORRELATED_COLUMNS`, class balance), and
those are real and useful — but their codes do not start with `LEAKAGE_`,
so the gate ignores them by design, and correctly so: `leakage_summary`'s
own docstring explains that treating every critical finding as a leakage
block "is how a precise control turns into an unusable one."

**Why this was invisible.** The golden-path acceptance test calls
`.detect()` by hand as part of its *setup*. So the test proves the detectors
work and proves the gate blocks a leaking plan — both true — while never
exercising the question of who calls the detectors in production. The
measured precision/recall from week 5 (recall 1.000, precision 0.857) is
equally real and equally disconnected.

**Status: unresolved, and it needs a decision before it is built** — the
leakage detectors are on `CLAUDE.md` §4.1's stop-and-ask list. Detection
needs the target (so it cannot run at upload time, when no target exists)
and it needs the dataset bytes (so it is real work, not a profile lookup).
The candidate designs and their trade-offs are in §3.5.

---

## 2. Decisions, made

These were open going into this roadmap. All five are now settled and are
binding on the weeks below.

### D1 — Redis stays as it is

`redis:7-alpine` floats onto Redis 7.4+, which is **RSALv2/SSPL:
source-available, not OSI open source**. Valkey (BSD-3) and `redis:8-alpine`
(AGPL-3.0) were both offered; the decision is to keep Redis unchanged.

**Consequence, which must be honoured in 12.2:** the README may not claim a
"fully open-source stack" without qualification. It states the licence
position plainly and names Valkey as the drop-in for anyone who needs strict
OSI compliance. An unqualified claim would be the same species of
unfalsifiable assertion this product exists to catch.

### D2 — ADR-010's "hosted primary" is amended, not kept and not reversed

ADR-010 reasoned that hosted providers should be primary because "native
structured output matters disproportionately here — constrained decoding
produces valid `PlanSpec` JSON far more reliably than reprompting a small
local model."

**That premise was tested this week and came back half right.** A 3B local
model (`llama3.2`) did fail `PlanSpec` validation — but it failed on *shape*,
not on capability: it produced correct model keys and correct metrics inside
a flat object instead of the required nested one, twice, on both the first
attempt and the reprompt. The fix was not a bigger model or a hosted
provider. It was adding a worked example of the exact JSON shape to the
system prompt, after which the same 3B model produced valid plans on the
first attempt. A hosted 120B model on Groq then did the same.

So the honest conclusion is: **provider choice is a deployment decision, not
an architecture decision** — which is precisely what ADR-010's port was built
to make true, and the first time that claim has actually been exercised.

The settled position:

- **Ollama is the reference path.** Fully open source, no API key, no cost,
  works offline. This is what makes the repository runnable by anyone who
  clones it, and it is what CI uses.
- **OpenAI-compatible hosted providers are an optional accelerator**, for
  when iteration speed matters. Groq is a commercial service; the models it
  serves are open-weight; `LLMPort` means neither fact reaches any agent.
- **The default stays `stub`**, which fails loudly on first call. A worker
  that was never explicitly told to use a real provider must not quietly
  invent plausible output.
- **Deliverable: ADR-012**, recording the amendment and the measurement that
  justified it.

### D3 — Human revisions get their own budget

`MAX_REVISIONS = 2` exists to stop an LLM retry loop. It is not a ration on
human judgement. A user-initiated revision uses a separate counter.

### D4 — Jaeger for traces

Apache-2.0 (versus Grafana Tempo's AGPL-3.0), simpler to operate, and at this
scale Tempo's tighter Grafana integration buys little.

### D5 — The share link is in scope

Week 16 ships it. It is the most product-valuable item on this roadmap and
the only one that requires a security design before any code is written —
see the gate in §7.

---

## 3. Week 12 — finish what is open

**Size:** ~2–3 focused days. **Depends on:** nothing.

| # | Deliverable | Acceptance criteria |
|---|---|---|
| 12.1 | Run the load test at 10/50/100/250 → `docs/deploy/load-test-results.md` | Real p50/p95/p99, RPS and error rate per level, **and the bottleneck named with evidence** — `EXPLAIN ANALYZE`, pool exhaustion or CPU saturation. `CLAUDE.md` §4.5: no number this document cannot point at |
| 12.2 | `README.md` | Problem statement, the leakage demo as the headline, architecture diagram, one-command quickstart, ADR links, and D1's licence qualification stated plainly |
| 12.3 | `LICENSE` | MIT, matching `pyproject.toml`'s declared metadata |
| 12.4 | Demo recording | Shows a result that looks excellent being caught as leakage and corrected. `CONTEXT.md` §99: this is the pitch |
| 12.5 | ADR-012 — LLM provider adapters | Records D2 and the measurement behind it |
| 12.6 | Week-12 entries in `PROGRESS.md` and `CLAUDE.md` §12 | Same voice as every prior week: what was built, what was decided, what was corrected |
| 12.7 | `docs/learning/phase-12-ui-observability-deploy.md` | Quiz asked, answered, graded, appended |

**Tools:** Locust (MIT); OBS Studio (GPL-2.0) or ShareX (GPL-3.0) with ffmpeg
(LGPL/GPL) for the recording.

---

## 3.5 Week 12.5 — wire the leakage detectors  ✅ DONE 2026-09-22

**Decision: Option A, with the parse moved into the sandbox.** Delivered:

- `detect_leakage` job type, enqueued by `create_investigation` in place of
  the graph job, with migration `f3b81d0c92a5` widening the `jobs_type_check`
  allow-list — the database constraint caught the missing type on the first
  run, exactly as CLAUDE.md §6 intends.
- `detect_leakage_handler` runs the detectors and **enqueues the graph job in
  the same transaction**, so findings and the job that reads them are one
  commit. Neither half can exist without the other.
- `LeakageRequest` / `LeakageOutcome` on the sandbox protocol
  (`PROTOCOL_VERSION` → 1.1.0), and `LeakageService` now takes a required
  `SandboxPort`. This was not optional: `_load()` called `pd.read_csv` in the
  worker process, so wiring detection up without moving it would have put
  untrusted CSV parsing back in the worker and falsified §90's claim that the
  parse runs inside the sandbox — a claim week 9 earned and which had stayed
  true only because this code path was dead.
- `tests/integration/test_leakage_wiring.py` — four tests asserting the thing
  nothing asserted before: that creating an investigation *causes the
  detectors to run*, that the chain is one transaction, and that redelivery
  converges rather than duplicating.

**Verified live**, not only in tests: a real upload through the real API and a
real Docker container produced `LEAKAGE_TARGET_DUPLICATE` on `churn_status`
and `LEAKAGE_TEMPORAL` on `activity_date`, and `graph.investigate_dataset`
logged `critical: 2` where it had logged `critical: 0` for its entire history.

Full suite: 659 passing.

### Why this was chosen over the alternatives *(kept for the record)*

Detection needs two things that constrain where it can live: **the target**
(so it cannot run at upload, when no target exists yet) and **the dataset
bytes** (so it is genuine work — mutual information over real columns — not
a lookup against the stored profile).

### Option A — a `detect_leakage` job, enqueued when the investigation is created

Matches the existing architecture most closely: expensive work is a job
(`CLAUDE.md` §6), and `investigate_dataset` keeps reading findings exactly
as its docstring says it does.

*Cost:* introduces an ordering dependency between two queued jobs — the
leakage job must finish before `run_investigation` reads findings. The queue
has no job-dependency primitive today, so this means either chaining
(the leakage handler enqueues the graph job on success) or polling. Chaining
is the smaller change and keeps the invariant checkable.

### Option B — run the detectors inside the `investigate_dataset` node

Fewest moving parts: the node already holds the `ProblemSpec` and the
dataset version, and it is already labelled `DETERMINISTIC`. No new job, no
ordering problem.

*Cost:* contradicts that node's own docstring, and it puts a
dataset-bytes-sized piece of work inside a graph node that currently does
only cheap reads. It also parses the CSV outside the sandbox, which is the
exact residual risk `threat-model.md` §90.1 was closed by moving parsing
*into* the sandbox in week 9. **This option reopens a closed threat-model
item**, which is the strongest argument against it.

### Option C — detect inside the sandbox, as part of the existing profiling run

Keeps CSV parsing inside the isolation boundary, where week 9 put it.

*Cost:* profiling runs at upload time, when the target is unknown — so this
needs either a second sandbox run once the target exists, or a
target-agnostic pre-pass that computes the expensive column statistics once
and lets a cheap target-aware step finish the job later. The second is
genuinely attractive (it is how the profiler is already structured) but it
is the largest change of the three.

### Recommendation

**Option A**, with the leakage handler chaining the graph job on completion.
It preserves the sandbox boundary, matches the queue-for-expensive-work
rule, and leaves `investigate_dataset` honest. Option B is faster to write
and reopens a threat-model item we deliberately closed — that trade is not
worth one day of work.

**Not building this yet.** It touches the leakage detectors, which
`CLAUDE.md` §4.1 puts on the stop-and-ask list.

---

## 4. Week 13 — Engineer Override  ✅ DONE 2026-09-24

**Size:** ~4–5 days. **Depends on:** nothing. **Do this first of the new work.**

`CONTEXT.md` §5 ("User-Controlled Planning") and §38 ("Engineer Override")
are not decorative sections — they are the product's claim that the agent
proposes and the human decides. Today the human's only verbs are Approve and
Reject. The revision machinery exists and is reachable **only by the Skeptic
rejecting a plan automatically**. A human cannot say "use gradient boosting
instead, our infrastructure already runs it" and get a revised plan.

This is the largest gap between what the system claims to be and what it
does.

| # | Deliverable | Notes |
|---|---|---|
| 13.1 | `POST /api/v1/plans/{plan_version_id}/revise` | Body `{requested_change, reason}`. Creates plan **v2** as `PROPOSED`; v1 becomes `SUPERSEDED` |
| 13.2 | Human-driven revision in `PlanService` | Reuses `_revision_system_prompt` and `validate_plan_set`. The human's text enters the prompt as **fenced, labelled untrusted data**, exactly as dataset column names do — a user is not an authority either |
| 13.3 | Trade-off explanation on the response | §5's "From / To / Why / Trade-off". The LLM explains; it does not decide |
| 13.4 | The deterministic gate still wins | A human asking for a critically-leaking column is **rejected**, identically to the LLM. This is the test that proves the prime directive holds for humans too |
| 13.5 | Frontend: "Request changes" | Textarea on a `PROPOSED` plan, plus a v1↔v2 comparison |
| 13.6 | Tests | Authorization (cannot revise another user's plan), domain (leakage still blocks), integration (v1 `SUPERSEDED`, v2 `PROPOSED`), agent test on `StubLLM`, and a test that the separate revision budget (D3) is enforced |

**Delivered, with one correction to 13.2 and one restriction beyond what this
table specified.** 13.2 said `validate_plan_set` — implemented with
`validate_plan` instead, matching `generate_revision`'s own existing,
already-justified choice: `validate_plan_set` on a one-plan list always
raises `PLAN_SET_HAS_NO_BASELINE` for a non-baseline plan, which is the exact
false positive that method was written to avoid the first time. And the
endpoint is restricted to **non-baseline candidates only** — see
`PROGRESS.md`'s Week 13 entry for why revising the baseline would silently
resurrect it through `ExecutionService._find_baseline`. Full detail,
including the latent rationale-prompt gap found and closed in the same file:
`PROGRESS.md`, Week 13; `CLAUDE.md` §12, Phase 13.

---

## 5. Week 14 — Cost, usage, and a real audit trail  ✅ DONE 2026-09-28

**Size:** ~4–5 days. **Depends on:** nothing. **Precedes week 16**, which
displays this data.

Three tables `CONTEXT.md` §51 lists as core, none of which exist. ADR-010
states that usage is "recorded per node in `agent_runs`" — it never was.
"What did this investigation cost and how long did each step take" is the
first question any engineer asks of an AI tool, and today there is no answer
that survives a log rotation.

| # | Deliverable | Notes |
|---|---|---|
| 14.1 | Migration: `agent_runs` | `investigation_id, node, model, prompt_tokens, completion_tokens, duration_ms, status, created_at`. `LLMUsage` already flows through every call; it only needs persisting |
| 14.2 | Migration: `audit_logs` | §87's who / what / when / which resource / result / correlation_id |
| 14.3 | Audit entries on state-changing endpoints | register, login, upload, investigation create, plan approve / reject / revise |
| 14.4 | `GET /api/v1/investigations/{id}/runs` | Per-node cost and latency breakdown |
| 14.5 | LLM Prometheus metrics | `infrastructure/metrics.py` skipped these explicitly *because only a stub existed*. Two real providers exist now; that reason is spent |
| 14.6 | Frontend: "Cost & timing" panel | On the investigation page |
| 14.7 | Tests | One per deliverable, plus an authorization test on 14.4 |

**Store tokens, not money.** Tokens are a measured fact returned by the
provider. Currency is a display-time calculation from a configurable
per-model rate defaulting to zero. Persisting a fabricated dollar figure
would be exactly the class of unfalsifiable number this product exists to
refuse.

**`tool_calls` is deliberately deferred.** There is no general tool-calling
layer, so the table would be empty. Recorded as a decision rather than built
as a stub.

**Delivered, with one correction to this section's own premise.** 14.1 said
"`LLMUsage` already flows through every call; it only needs persisting." It
did not. Usage reached the database on one path — a planner that
*succeeded*. `PlannerRejectedError` carries no usage, so two paid, rejected
attempts left no trace; the Skeptic's and the Decision's narration calls
never read `response.usage` at all. Persisting what flowed would have
recorded the cheap runs and missed the expensive failures. So usage is
metered at the port instead (`agents/metering.py::MeteredLLM`) — the one
boundary every call crosses — with a per-node run scope in a contextvar, and
one `agent_runs` row per node *execution*, deterministic nodes included, in
its own transaction. Decided with Sri, 2026-09-27, over threading usage
through every return and error type.

Audit rows: SUCCESS in the same transaction as the change, DENIED committed
alone before the 404 — also decided 2026-09-27, over an after-commit write
at the API edge (not atomic) and per-table triggers (cannot see the actor or
audit a denial). Full detail: `PROGRESS.md`, Week 14; residual risk:
`threat-model.md` §96.

**Still not built, and now stated where it was promised:** the per-
investigation LLM *budget* (ADR-010, `data-model.md` §3.8). `agent_runs` is
the record a budget would read; nothing enforces one yet.

---

## 6. Week 15 — Tracing and the missing API surface

**Size:** ~4 days. **Depends on:** nothing. **The API-surface half (15.4–15.7)
is done; tracing (15.1–15.3) is not** — split deliberately, since one is a
new external service and a cross-cutting instrumentation decision, and the
other extends patterns this codebase already has.

| # | Deliverable | Notes |
|---|---|---|
| 15.1 | OpenTelemetry on the critical path | **Not started.** `opentelemetry-instrumentation-fastapi`, `-sqlalchemy`, `-httpx` (Apache-2.0), plus manual spans on graph nodes and sandbox runs |
| 15.2 | Jaeger in `docker-compose.yml` and `docker-compose.prod.yml` | **Not started.** D4. Pinned by tag, not `latest` |
| 15.3 | Trace id in structured logs | **Not started.** So a log line and a span are one click apart |
| 15.4 | `GET /api/v1/jobs/{job_id}` | ✅ **Done.** A job carries no owner column — `payload` is ids only, and which id depends on `type` — so `JobReadService` dispatches per type to the right ownership chain, with a coverage test guarding every `JOB_TYPES` member |
| 15.5 | `GET /api/v1/executions/{id}`, `POST /api/v1/executions/{id}/cancel` | ✅ **Done**, via a new `ExecutionReadService` — never `ExecutionService`, which owns `.execute()`. Cancel resolves the backing job by `resume:{plan_version_id}` and is stated honestly: it stops a queued or between-attempts job, not a container already training (no per-node or mid-sandbox check exists — still true since week 8) |
| 15.6 | `PATCH`/`DELETE /api/v1/projects/{id}`, `GET /api/v1/datasets/{dataset_id}` | ✅ **Done.** `DELETE` is a **soft** delete via `projects.deleted_at` — a column and partial index built in week 2/3 with no writer until now. Found while designing this endpoint, which changed the decision: nothing cascades, so a project with real evidence history deletes exactly as cleanly as an empty one. `GET /datasets/{id}` reuses `DatasetService.get_owned_dataset`, built in week 14 with no route until now |
| 15.7 | An authorization test **per endpoint** | ✅ **Done** — see `PROGRESS.md`, Week 15, for the full list |

**A real bug found and fixed along the way, outside this table:** `api/errors.py`'s validation-error handler crashed with a 500 on any Pydantic `@model_validator` that raises a plain `ValueError` — `UpdateProjectRequest`'s "at least one field" check was the first one in this codebase, and it exposed that `exc.errors()` can carry the raw exception object, which `json.dumps` cannot serialize. Fixed with `pydantic_core.to_jsonable_python`, with its own regression test (`tests/unit/test_error_mapping.py`) so the next custom validator does not rediscover it.

---

## 7. Week 16 — The Trust Report

**Size:** ~5 days. **Depends on:** week 14 (displays cost and timing).

Today the only way to see a conclusion is to hold an account on this
instance. Real work requires showing a result to a manager, a reviewer, or a
teammate who will never log in. This is the week that makes the output
leave the building.

| # | Deliverable | Notes |
|---|---|---|
| 16.1 | `GET /api/v1/investigations/{id}/report` | Composed, read-only: problem → dataset version and checksum → findings → approved plan → measured results → Skeptic verdict and findings → decision, confidence, limitations → the full evidence chain with provenance |
| 16.2 | Standalone HTML render, print-to-PDF friendly | No new dependency. WeasyPrint (BSD-3) only if server-side PDF is genuinely wanted |
| 16.3 | Shareable read-only link | Signed, **expiring**, scoped to exactly one investigation, read-only, revocable |
| 16.4 | Frontend: "Export / Share report" | Completed investigations only |

> ### ⚠ Gate — do not write code for 16.3 first
>
> A URL that grants access without a login is a **new authentication path**,
> and `CLAUDE.md` §4.1 designates auth as stop-and-ask territory. Before any
> implementation:
>
> 1. **A share-token ADR** (unnumbered; 013 is the pivot) — share tokens: what they grant, for how long, how they are
>    revoked, and why this is not simply a second, weaker login.
> 2. **A `threat-model.md` section** naming its tests: token cannot be
>    widened to another investigation, expiry is enforced server-side,
>    revocation is immediate, the token grants read and nothing else, and a
>    leaked link exposes exactly one investigation and never the account.
>
> The tests come from the threat model, as every other security control in
> this project does.

---

## 8. Week 17 — optional, post-V1

Only if the above lands cleanly. In rough order of value:

- Re-run the leakage evaluation harness; publish updated precision/recall
- `ToolGateway` + `PolicyEngine` — ADR-009 promises these as MCP's
  substitute and neither exists. The authorization they would centralise is
  currently correct but scattered
- The scope doc's own "week 13 bonus": one MCP server wrapping the dataset
  tools, now that the shape is forced
- RAG over ML methodology documents with pgvector (`CONTEXT.md` §22–23)

---

## 9. Open-source position

Stated once, honestly, and referenced by the README rather than restated
there.

| Component | Licence | Note |
|---|---|---|
| PostgreSQL | PostgreSQL License | OSI |
| **Redis 7.4+** | **RSALv2 / SSPL** | **Source-available, not OSI.** Kept by decision D1. Valkey (BSD-3) is a drop-in for strict compliance |
| MinIO | AGPL-3.0 | OSI. Pin the tag — `:latest` contradicts ADR-005's own reproducibility argument |
| Prometheus | Apache-2.0 | OSI |
| Grafana | AGPL-3.0 | OSI |
| Caddy | Apache-2.0 | OSI |
| Jaeger | Apache-2.0 | OSI, added week 15 |
| OpenTelemetry | Apache-2.0 | OSI, added week 15 |
| Locust | MIT | OSI |
| Ollama | MIT | OSI — the reference LLM path |
| Groq | Commercial service | Not open source. Optional accelerator only; swappable via `LLMPort` |

---

## 10. Not building

Unchanged from `00 scope and plan.md` §2 and `CONTEXT.md` §96, and still
correct: Kubernetes, Kafka, microservices, service mesh, multi-region, deep
learning models, a model registry, AutoML, and load testing to 1000 users.

The rule that governs additions has not changed either: *what requirement
does this solve today?* "It might be useful later" remains a no.

---

## 11. Definition of done

This roadmap is complete when:

- A load-test report exists with measured numbers and a named bottleneck
- A stranger can clone the repository, read the README, run one command, and
  reach the leakage demo — using only the open-source path
- A user can disagree with a plan, say why, and receive a revised plan whose
  trade-off is explained and whose safety gates still hold
- "What did this investigation cost, how long did it take, and who did what"
  are answerable from the database, not from logs
- A request can be traced from the browser through the API, the queue, the
  worker and the sandbox
- A finished investigation can be handed to someone without an account,
  through a link that expires and grants nothing else
