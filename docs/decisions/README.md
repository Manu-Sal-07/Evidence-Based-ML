# Architecture Decision Records

Each ADR records one decision that was expensive to make and would be expensive to reverse.

Format: **Context → Options → Decision → Consequences → Revisit when**.

The "Revisit when" section is the one most ADRs omit and the one that makes them useful.
A decision without a documented trigger for reconsidering it becomes dogma.

| ADR | Title | Status |
|---|---|---|
| [001](001-modular-monolith.md) | Modular monolith over microservices | Accepted |
| [002](002-postgresql.md) | PostgreSQL as the single system of record | Accepted |
| [003](003-declarative-plan-spec.md) | Declarative plan spec instead of LLM code generation | Accepted · partly superseded by 016 |
| [004](004-postgres-job-queue.md) | Postgres SKIP LOCKED job queue instead of Celery | Accepted |
| [005](005-sandbox.md) | Docker-per-run sandbox | Accepted |
| [006](006-langgraph.md) | LangGraph for orchestration | Accepted |
| [007](007-object-storage.md) | MinIO / S3 for dataset and artifact bytes | Accepted |
| [008](008-auth.md) | Access JWT + rotating refresh cookie with reuse detection | Accepted |
| [009](009-no-mcp-in-v1.md) | No MCP servers in V1 | Accepted |
| [010](010-llm-port.md) | Provider-agnostic LLM port, hosted primary, local fallback | Accepted · amended by 012 |
| [011](011-sync-sqlalchemy.md) | Sync SQLAlchemy in both processes, not async | Accepted |
| [012](012-llm-provider-adapters.md) | Ollama is the reference LLM path, hosted is an accelerator | Accepted |
| [013](013-audit-the-users-pipeline.md) | Audit the user's pipeline instead of training on an uploaded CSV | Accepted |
| [014](014-capture-and-reconstruct.md) | Capture and reconstruct; never rewrite user code | Accepted |
| [015](015-trust-model-per-mode.md) | Trust model per mode; capture artifacts unpickled only inside a sandbox | Accepted |
| [016](016-user-code-in-the-trace-run-only.md) | User code may run, but only in the trace run | Accepted · supersedes part of 003 |
| [017](017-trace-image.md) | A separate image for audit trace runs | Accepted · extends 005, 015 |
| [018](018-measured-interventions-and-verdict-policy.md) | Interventions measured as paired repeats; verdict is a pure policy | Accepted · extends 014 |
| [019](019-audit-graph-and-prose-only-llm.md) | The audit is a LangGraph graph; the only LLM node writes prose | Accepted · applies 006, 010 |
| [020](020-benchmark-design.md) | The benchmark: labelled cases, three systems, metrics fixed before results | Accepted · decides the week-6 gate |
| [021](021-the-gate-criterion-named-the-wrong-quantity.md) | The gate criterion named the wrong quantity | Accepted · amends 020 |
| [022](022-pinned-data-for-notebooks-that-download-their-own.md) | Pinned data for notebooks that download their own | Accepted · extends 017 |
| [023](023-week-6-gate-failed-reuse-the-core.md) | The week-6 gate failed: clause 3 unmet, reuse the core | Accepted · resolves the gate |
| [024](024-fold-loops-and-per-target-means.md) | Replay hand-written fold loops and per-target means | Accepted · widens 014 |
| [025](025-steps-assigned-into-the-frame.md) | Steps assigned into the frame are linked by value, in the sandbox | Accepted · extends 014, 018 |
| [026](026-clause-3-on-a-pre-screened-sample.md) | Clause 3 retried on a sample pre-screened for a leak pattern | Accepted · revisits 023 |
| [027](027-an-older-trace-image-for-notebooks-of-their-day.md) | An older trace image, used only for notebooks that cannot run in the current one | Accepted · extends 014, 017 |
| [028](028-clause-3-met-on-a-pre-screened-sample.md) | Clause 3 met on a sample pre-screened for the leak; the gate passes | Accepted · supersedes 023 (clause 3 only) |
| [029](029-a-fresh-sample-of-recent-notebooks-with-frozen-code.md) | A fresh sample of recent notebooks, audited with frozen code | Accepted · pre-registered replication of 026 |
| [030](030-a-static-scan-of-agent-written-ml-code.md) | A static scan of agent-written ML code on GitHub, against human-written code | Accepted · pre-registered |
| [031](031-the-leaks-a-textbook-scan-misses.md) | The leaks a textbook scan misses, on the same GitHub sample | Accepted · pre-registered |
| [032](032-audit-github-ml-code-with-its-own-data.md) | Audit GitHub ML code with the data committed beside it | Accepted · pre-registered |
| [033](033-mount-the-whole-repository-into-the-trace-sandbox.md) | Mount the whole repository into the trace sandbox, as a filtered snapshot | Accepted |
| [034](034-audit-the-entry-point-of-agent-written-repositories.md) | Audit the entry point of agent-written repositories, with the whole repository mounted | Accepted · pre-registered |
| [035](035-follow-the-caller-to-audit-models-trained-inside-functions.md) | Follow the caller, to audit models trained inside functions | Accepted · pre-registered |
| [036](036-build-the-sandbox-images-locally-with-edml-setup.md) | Build the sandbox images locally with `edml setup`; publish nothing | Accepted |
