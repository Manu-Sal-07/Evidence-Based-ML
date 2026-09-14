"""Profile one stored dataset version, by hand.

**No longer the way profiling happens.** Week 8's queue took that over: an
upload enqueues a `profile_dataset` job in the same transaction that writes
the dataset version, and `app.worker` claims it. The prediction this script
carried for four weeks turned out to be right — the worker's loop replaced
the argument parsing and `ProfilingService.profile_version` did not change at
all.

Kept because it is still the shortest way to re-profile one version during
development without waiting for a worker to pick it up, and because `--force`
has no equivalent on the queue path (a job is keyed on the version, so a
second enqueue while one is outstanding is deliberately a no-op).

    uv run python scripts/profile_dataset_version.py <dataset_version_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from uuid import UUID

from sqlalchemy.orm import Session

from app.application.profiling import ProfilingService
from app.config import get_settings
from app.domain.errors import AppError
from app.infrastructure.db.engine import create_db_engine
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.logging import configure_logging
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_version_id", type=UUID)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if a profile already exists (default: reuse it).",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    engine = create_db_engine(settings)

    try:
        with Session(engine, expire_on_commit=False) as session:
            service = ProfilingService(
                sandbox=InProcessSandbox(),
                datasets=SqlAlchemyDatasetRepository(session),
                profiles=SqlAlchemyProfileRepository(session),
                object_store=S3ObjectStore(settings),
                uow=SqlAlchemyUnitOfWork(session),
            )
            result = service.profile_version(
                dataset_version_id=args.dataset_version_id, force=args.force
            )
    except AppError as exc:
        # A typed domain error is an expected outcome (no such version,
        # unparsable CSV, storage unreachable), not a crash — so it prints a
        # message and exits non-zero rather than dumping a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print(
        json.dumps(
            {
                "dataset_version_id": str(result.profile.dataset_version_id),
                "was_cached": result.was_cached,
                "profiler_version": result.profile.profiler_version,
                "row_count": result.profile.profile["row_count"],
                "column_count": result.profile.profile["column_count"],
                "findings": [
                    {"code": f.code, "severity": f.severity, "column": f.column_name}
                    for f in result.findings
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
