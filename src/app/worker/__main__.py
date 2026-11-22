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

from prometheus_client import start_http_server
from sqlalchemy import Engine, text

from app.config import get_settings
from app.infrastructure.db.engine import create_db_engine
from app.infrastructure.logging import configure_logging, get_logger
from app.infrastructure.metrics import QUEUE_DEPTH
from app.worker.composition import build_llm, build_worker

_log = get_logger("app.worker")


def _wire_queue_depth(engine: Engine) -> None:
    """A gauge computed on scrape, not maintained by hand.

    `set_function` runs this the moment Prometheus asks for `/metrics`, so
    the number is never stale between updates the way a value someone
    remembered to `.set()` at claim time could be — it is simply "what the
    table says right now," each time it is read.
    """

    def _current_depth() -> float:
        with engine.connect() as connection:
            return float(
                connection.execute(
                    text("SELECT count(*) FROM jobs WHERE status = 'QUEUED' AND run_after <= now()")
                ).scalar_one()
            )

    QUEUE_DEPTH.set_function(_current_depth)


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
    _wire_queue_depth(engine)
    # The worker serves no other HTTP (ADR-001: "not reachable from the
    # network") — this is a background thread inside the same process,
    # started once, purely so Prometheus has something to scrape.
    start_http_server(settings.worker_metrics_port)

    worker = build_worker(settings=settings, engine=engine, llm=build_llm(settings))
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
