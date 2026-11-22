# ADR-013 — Audit the user's pipeline instead of training on an uploaded CSV

**Status:** Accepted · 2026-11-23 · Governs `02 transition MVP plan.md`

## Context
The platform's flow is: upload a CSV, the Planner proposes a `PlanSpec`, our own executor trains models, the Skeptic challenges the result. Through week 12.5 the hard-to-replicate parts turned out to be the sandbox, the deterministic leakage detectors, the paired-fold rerun with a confidence interval (`domain/significance.py`), the evidence graph, and a verdict computed by policy rather than by a model.

The weak part is the front door. "Upload a CSV and we train our own models" asks a practitioner to abandon the pipeline they already have and trust a score they did not produce. It competes with every AutoML tool and answers a different question from the one people actually have: "is *my* number real?"

## Options
1. **Keep the CSV front door** and add more detectors.
2. **Audit the user's own pipeline**: run their notebook once under hooks, rerun it with each suspected problem fixed, report the measured score change per problem.
3. Static analysis of notebooks only (no execution).

## Decision
Option 2. The product sentence becomes: *other tools flag possible leakage; this one proves it by rerunning your pipeline with the leak removed and measuring the drop.*

## Why
- It answers the question the user actually has, on the code they actually wrote.
- It keeps the differentiator from CLAUDE.md §1 (a system that decides whether an ML result should be trusted) and makes it measurable: every finding carries a measured delta and a confidence interval.
- Option 3 can only flag, and flagging is what a frontier model already does. The rerun is what a model alone cannot do.
- It reuses the expensive parts (sandbox, significance, evidence graph, verdict policy) and discards only the cheap part (the upload path).

## Consequences
- A new core library, `src/app/audit/`, with **no database imports** (enforced by an import-linter contract). It returns an `AuditResult`; adapters persist it (a JSON file for the CLI, Postgres after the gate).
- The existing server keeps working and is **not** wired to the audit core until the week-6 gate.
- Infrastructure work is frozen until the gate: OpenTelemetry, the object sweeper, `ToolGateway`, load testing, any new server-side feature. `01 roadmap.md` records each as deferred, with its reason.
- Scope is tabular supervised pipelines on the sklearn API. Anything else is out of the MVP.
- The claim is falsifiable. If the benchmark does not beat a frontier model alone on confirmed precision and correction error, that is the finding, and the gate says to move the core to the next idea.

## Revisit when
The week-6 gate fails: the benchmark does not beat the frontier-model baseline, or fewer than 3 real notebooks show a verified inflation.
