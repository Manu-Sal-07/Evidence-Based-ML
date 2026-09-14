"""The worker process.

    uv run python -m app.worker

ADR-001's second process. It claims jobs, runs them, and stops when asked; it
serves no HTTP and is not reachable from the network.

Scaling is by process count, not by threads inside this one — the work is
CPU-bound, so the GIL would make extra threads cost coordination and buy no
parallelism. Two concurrent jobs means two of these.
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from app.infrastructure.db.engine import create_db_engine
from app.infrastructure.logging import configure_logging, get_logger
from app.worker.composition import build_worker

_log = get_logger("app.worker")


def main() -> int:
    parser = argparse.ArgumentParser(description="Claim and run queued jobs (ADR-004).")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Claim and run at most one job, then exit. Useful for smoke tests and cron.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    engine = create_db_engine(settings)

    worker = build_worker(settings=settings, engine=engine)
    try:
        if args.once:
            job = worker.run_once()
            _log.info("worker.once", claimed=str(job.id) if job else None)
            return 0
        # Installed only on the long-running path. A `--once` invocation that
        # replaced the caller's SIGINT handler would be a surprising side
        # effect for a process that exits in seconds anyway.
        worker.install_signal_handlers()
        worker.run_forever()
    finally:
        # The pool is closed on the way out whatever happened. A worker that
        # exited leaving connections open would hold them until Postgres times
        # them out, against the same cluster-wide ceiling week 1 warned about
        # — and a rolling deploy starts the replacement before that happens.
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
