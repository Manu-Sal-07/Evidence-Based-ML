# ADR-001 — Modular monolith over microservices

**Status:** Accepted · 2026-09-06

## Context
Six domains: auth, projects, datasets, planning, execution, evidence. One developer, twelve weeks.

## Options
1. **Microservices** — one service per domain.
2. **Modular monolith** — one deployable API, one worker process, hard internal module boundaries.

## Decision
Modular monolith. Two processes: `api` and `worker`, split by **failure profile and scaling axis**, not by domain.

## Why
Microservices solve organisational problems — independent deployment by independent teams — at the cost of network partitions, distributed transactions, service discovery, and distributed debugging. With one developer, there is no organisational problem to solve, so you would pay every cost and collect no benefit.

The API/worker split is different: it is not a domain boundary, it is a **resource boundary**. A 10-minute `fit()` inside the request process starves latency-sensitive traffic. That is a real, measured reason.

## Consequences
- One deploy unit, one debugger, one log stream, local transactions everywhere.
- Module boundaries must be enforced mechanically or they rot. `import-linter` contract in CI: `domain/` may not import `fastapi`, `sqlalchemy`, `redis`, or any provider SDK. **A dependency rule that isn't tested is a comment.**
- Communication between modules goes through application services, never by reaching into another module's repositories.

## Revisit when
A specific module needs to scale independently (measured, not imagined), or a second team owns a domain and deploy coupling becomes the bottleneck. The seams are already drawn, so extraction is refactoring rather than rewriting — which is the actual payoff of doing the monolith *modularly*.
