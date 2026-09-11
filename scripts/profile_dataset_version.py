"""Profile one stored dataset version.

The queue is week 8. Until it exists, this script is how profiling is
actually driven — and having it means `ProfilingService` has a real caller
today rather than being scaffolding waiting for a worker (week 1 deleted
`create_session_factory` for exactly that reason).

It is also a preview of the worker's shape: build a session, build the
service from repositories, call one function, commit. When week 8 lands, the
worker's loop replaces the argument parsing and nothing else changes.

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
