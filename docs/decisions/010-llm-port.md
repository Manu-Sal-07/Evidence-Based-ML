# ADR-010 — Provider-agnostic LLM port, hosted primary, local fallback

**Status:** Accepted · 2026-09-06

## Context
Four graph nodes call a model. Providers change, prices change, and CI must not depend on a paid API or a network.

## Decision
An `LLMPort` interface in `domain/interfaces`, with two adapters in `infrastructure/`: a hosted provider (primary) and Ollama (local dev, CI, offline).

## Why
A provider SDK imported directly into agent code is a design smell — it welds the most volatile dependency in the system to its core. The port costs about fifty lines.

Hosted primary because **native structured output matters disproportionately here**: constrained decoding produces valid `PlanSpec` JSON far more reliably than reprompting a small local model, and plan validity is on the critical path. Local adapter because tests must run offline, for free, deterministically.

## Design
- **Model tiering:** cheap model for classification-shaped nodes (`understand_problem`), stronger model for `generate_plans` and Skeptic narration.
- **Cost control:** per-investigation token/cost budget checked before each LLM node; exceeding it fails the node with `BUDGET_EXCEEDED` rather than silently spending. Usage recorded per node in `agent_runs`.
- **Failure policy:** retry with exponential backoff on 429/5xx; on invalid structured output, reprompt **once** with the validation error, then hard fail. Never repair malformed output with regex — a silently repaired plan is a plan nobody reviewed.
- **Degraded mode:** if the provider is unreachable, deterministic features (profiling, leakage detection, metrics, evidence) continue to work and the investigation parks in `NEEDS_LLM`. **The core value of the product survives a total LLM outage** — this is a deliberate design property and one of the better things to say about the system.
- Tests use a recorded/stub adapter. No test hits a live model.

## Revisit when
Local models become reliable enough at constrained decoding to be primary, which would remove the only recurring cost in the system.
