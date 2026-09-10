# ADR-002 — PostgreSQL as the single system of record

**Status:** Accepted · 2026-09-06

## Context
Highly relational data (users → projects → datasets → investigations → plans → executions → evidence), with strong integrity, auditability and provenance requirements.

## Options
1. PostgreSQL
2. MongoDB
3. Postgres + a separate document store for profiles/specs

## Decision
PostgreSQL 16 for everything relational, with `JSONB` for genuinely variable-shaped payloads.

## Why
The core value of this product is **being able to trust a conclusion**, which means foreign keys, transactions and constraints are features, not overhead. Half the correctness guarantees in the data model are expressed as `CHECK` constraints and triggers; a schemaless store would move all of them into application code where they can be bypassed.

Option 3 adds a second store, a second failure mode and a second consistency problem to solve a problem `JSONB` already solves.

## Consequences
- Single-node Postgres is a single point of failure in V1. Accepted, documented in the failure table.
- `JSONB` discipline required: nothing in a `WHERE`, `JOIN`, or authorization check lives in JSON.
- Every `JSONB` column has a Pydantic model validated on write.

## Revisit when
Measured read pressure justifies replicas (add a read replica and route read-only queries), or `audit_logs`/`metrics` growth justifies partitioning. Neither is close.
