# ADR-006 — LangGraph for orchestration

**Status:** Accepted · 2026-09-06

## Context
The workflow has conditional routing, a bounded revision loop, and — critically — a **human approval pause that can outlive the process**.

## Options
1. Hand-rolled state machine over the `investigations.status` column.
2. LangGraph with a Postgres checkpointer.
3. A general workflow engine (Temporal, Prefect).

## Decision
LangGraph.

## Why
Option 1 is genuinely tempting and would teach more. What it does not give you cheaply is durable checkpoint/resume with a typed state object — and that pause is the single hardest requirement in V1. Reimplementing checkpointing correctly is a project of its own.

Option 3 is the right answer at a larger scale and the wrong one here: an extra server, an extra deployment, an extra operational model, for one workflow.

## Consequences
- **Graph state must be fully serializable.** No DataFrames, no file handles, no clients. State holds IDs and pointers; nodes re-fetch. Enforced by making state a Pydantic model.
- **Resume must be idempotent**, because a redelivered job re-enters a node that may have partially completed.
- The framework is a dependency in `agents/` only. Nodes call application services; the domain never imports LangGraph, so the framework stays replaceable.
- Every node is explicitly labelled `LLM` or `DETERMINISTIC` — see the HLD node table. Only four nodes touch a model.

## Revisit when
Workflow needs span multiple services, or scheduling/signalling requirements outgrow a single graph. Then Temporal.
