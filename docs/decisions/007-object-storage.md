# ADR-007 — MinIO / S3 for dataset and artifact bytes

**Status:** Accepted · 2026-09-06

## Context
Datasets up to ~100 MB, plus model artifacts, plots and reports per experiment run.

## Options
1. Postgres `BYTEA` / large objects
2. Local filesystem on the worker
3. **S3-compatible object storage (MinIO locally, S3 in production)**

## Decision
Option 3. Postgres stores metadata and a `storage_uri`; bytes live in object storage.

## Why
Blobs in Postgres bloat the WAL, inflate backup and restore times, and evict useful pages from the buffer cache — you pay for that on every query, not just on the ones touching the blob. Option 2 breaks the moment there is more than one worker, and makes workers stateful (so they can no longer be killed freely).

## Consequences
- Two-phase deletes: object storage and the database can disagree. Reconciliation job sweeps orphaned objects; deleting the row is the source of truth.
- **Uploads must stream**, never buffer — checksum computed during the stream. Buffering a 100 MB upload in memory is a trivial DoS.
- Layout: `datasets/{project_id}/{dataset_id}/{version}/raw.csv`, `artifacts/{execution_id}/{run_id}/...`
- Objects are immutable; a new version is a new key. Content-addressed by SHA-256, which is what makes provenance verifiable.

## Revisit when
Never, realistically. This is the standard answer and it scales.
