# ADR-019 — The audit is a LangGraph graph; the only LLM node writes prose

**Status:** Accepted · 2026-12-05 · Applies ADR-006 and ADR-010 to the audit; decided with Sri

## Context
Week 4 of the transition plan asks for the audit stages as a LangGraph graph with optional LLM nodes and a per-audit token budget. The prime directive says the LLM proposes and explains and deterministic code decides. The graph must add a human question (which column identifies an entity) without becoming a second orchestrator next to `run_audit`.

## Options
1. **Thin graph, LLM prose only.** Stages become nodes; the single LLM node attaches an explanation to a finding after the verdict is computed.
2. Graph plus an LLM node that *proposes* extra candidate columns. Higher recall, but notebook text enters a prompt and needs a real model to evaluate honestly.
3. No graph; keep `run_audit` as a function.

## Decision
Option 1.
- `audit/graph/` holds the graph (the only `audit` package allowed to import LangGraph; a contract enforces it, and `audit.api` / `audit.cli` are the only importers of the graph). In-memory checkpointer: no database. `run_audit` builds and drives the graph: there is one pipeline, not two.
- Every node is labelled `LLM` or `DETERMINISTIC` as data in `NODE_KINDS`; a test asserts exactly one LLM node, `explain`.
- The `explain` node runs **after** `judge`. Statuses, scores and specs are already final; the node returns a copy with `Finding.explanation` set, and a test asserts nothing else changes, even when the model obeys a prompt injection.
- Facts reach the model only inside a JSON-encoded `<data>` block with `<` escaped, so a hostile column name cannot close the block; output is a schema-validated `{"explanation": ...}` with one reprompt, never regex repair. Reports label the text as model-written and escape it.
- The token budget (`TokenBudgetLLM`) wraps any `LLMPort` and is itself one. It refuses *before* calling when `estimated prompt + max_output_tokens` does not fit, reserves the worst case under a lock, and replaces it with the provider's actual usage. A refused or failed LLM call costs the audit its prose, never its result.
- The human question is a LangGraph `interrupt` in `confirm_metadata`, only when the run is interactive and the entity key had to be inferred from features. A different answer re-runs the data checks with the user's column.
- A second interrupt, `confirm_columns` (DETERMINISTIC, added 2026-12-10, ADR-018 amendment), asks which `DROP_COLUMN` candidates were recorded after the outcome. It is asked before measuring, because a measured drop cannot answer it.
- The `edml` command's composition root (`app/edml.py`) reads `EDML_LLM_*`, builds the adapter and injects it into the CLI, because the audit core may not import an infrastructure adapter. No provider configured means `--llm` stops with a message (ADR-012: stub fails loud).

## Consequences
- The cell-labelling LLM node from the plan is **not built**: it would put notebook source into a prompt, a larger injection surface than finding facts, and it has no effect on a decision. Revisit with a real model and an injection test.
- A model can still write a misleading paragraph. Mitigation is structural, not a guarantee: the paragraph has no authority, sits under the computed status, and is labelled.
- Not measured: how good explanations from a small local model are; that needs an Ollama run, not a stub.
