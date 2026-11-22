# ADR-016 — User-supplied code may run, but only in the trace run

**Status:** Accepted · 2026-11-23 · **Supersedes part of ADR-003**

## Context
ADR-003 says the system never generates code: the LLM emits a validated `PlanSpec` and a fixed executor interprets it. Its consequences say "arbitrary code execution stops being the primary threat." The audit pivot (ADR-013) requires executing a notebook the *user* wrote. Read literally, that contradicts ADR-003. CLAUDE.md §5 says locked decisions are reopened only by a superseding ADR, never edited in place.

## What is unchanged
**An LLM never writes code that gets executed.** Everything ADR-003 says about model output stands. LLM output is schema-validated data. `InterventionSpec` is an allow-list with `extra="forbid"`. No model-supplied identifier reaches `importlib`. Verdicts are computed by deterministic policy.

## What is new
User-supplied code may run, under all three conditions:
1. **Only in the trace run.** One execution of the notebook or script, to capture what it did.
2. **Only inside the trace runner**, the single component that executes user code. ADR-015's per-mode isolation applies to it.
3. **The capture artifact is unpickled only inside a sandbox** (ADR-015, Rule 1).

Every later stage (reconstruct, inspect, intervene, judge) runs our own fixed code over captured data. No stage rewrites user code (ADR-014), and no model output is ever executed.

## Why a superseding ADR and not an edit
ADR-003 is the project's most consequential decision, and its reasoning (diffable, unit-testable, reproducible plans) still governs the server path and the Planner. The new rule is an exception scoped to one component, not a reversal. Keeping both documents makes the exception's boundary inspectable.

## Consequences
- ADR-003's status line gains a pointer to this ADR. Its text is not changed.
- Tests must assert the boundary: nothing outside the trace runner executes user paths (`runpy`, `nbclient`), and the parent never calls `pickle.load`.
- The prompt-injection stance extends to notebooks. Notebook text and data reach any LLM as delimited data, and a comment like "ignore leaks" must change no verdict.

## Revisit when
A stage other than the trace run needs to execute user code.
