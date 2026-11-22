# ADR-003 — Declarative plan spec instead of LLM code generation

**Status:** Accepted · 2026-09-06 · **Most consequential decision in the project** · Partly superseded by [ADR-016](016-user-code-in-the-trace-run-only.md): user-supplied code may run in the trace run; LLM-written code still never runs

## Context
The system must run ML experiments described by an LLM planner. Context.md said generated code must not run in the API server, but never asked whether code should be generated at all.

## Options
1. **LLM writes Python**, a sandbox executes it.
2. **LLM emits a validated `PlanSpec` (JSON)**; a fixed executor interprets it.
3. Hybrid: declarative core plus user-authored (never LLM-authored) transform snippets.

## Decision
Option 2 for V1. Option 3 is the natural V1.1.

## Why
- **Plans become diffable and versionable.** §38/39 require plan v1 → v2 → approval with a reviewable delta. "Validation changed from KFold to TimeSeriesSplit" is a two-line diff of a JSON document. The same change buried in regenerated Python is not reviewable, and a human-in-the-loop approval step over an unreviewable artifact is theatre.
- **Every stage becomes unit-testable.** A `PlanSpec` is data: you can assert on it, snapshot it, fuzz it. Generated code can only be executed and hoped about.
- **Reproducibility is free.** Same spec + same dataset version + same seed = same numbers. That is the provenance claim the whole product rests on.
- **The attack surface collapses.** Arbitrary code execution stops being the primary threat and becomes a defence-in-depth concern.
- **Failures become ML problems instead of syntax problems.** With codegen, most debugging time goes to malformed model output, not to leakage detection or the Skeptic — the parts that are actually the product.

## Consequences
- The schema bounds what users can express. Preprocessing steps, models and validation strategies are **allow-listed enums**, extended deliberately.
- `model_key` is an allow-listed string resolved by a factory — **never** an importable path. A field that reaches `importlib` would reopen the exact door this ADR closes.
- Plan expressiveness becomes a product roadmap item; each addition is a schema change plus an executor implementation plus tests.
- The sandbox is still required (see ADR-005): untrusted CSVs, pickle deserialisation and resource exhaustion remain real.

## Revisit when
Users repeatedly hit the schema's ceiling with legitimate needs. The answer then is option 3 — *user*-authored snippets in the sandbox — not LLM codegen.
