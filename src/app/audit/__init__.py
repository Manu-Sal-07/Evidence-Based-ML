"""The audit core: run a user's pipeline once, rerun it with each suspected
problem fixed, and report the measured score change (ADR-013, ADR-014).

**This package must not import a database, a web framework, a queue or an
object store.** It takes paths and plain values in and returns an
`AuditResult` out; adapters elsewhere persist it (a JSON file for the CLI,
Postgres only after the week-6 gate). The rule is enforced by an
import-linter contract in `pyproject.toml`, not by this comment.

Why the rule exists: the audit has to run as `pip install edml` on a laptop
with no Docker, no Postgres and no Redis. A single stray repository import
would quietly turn that into a server product, and the first sign would be a
user's `ModuleNotFoundError: psycopg`.

User code is executed only by the trace runner (ADR-016), and capture
artifacts are unpickled only inside a sandbox (ADR-015). Nothing else in this
package may do either.

Built out stage by stage, per `02 transition MVP plan.md`: trace (week 1),
reconstruct and inspect (week 2), intervene and judge (week 3).
"""
