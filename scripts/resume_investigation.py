"""Resume a paused investigation from its checkpoint.

    uv run python scripts/resume_investigation.py <investigation_id>

The second half of `hld.md` §4.4, and the half that matters. This process
shares **nothing** with the one that started the run — no memory, no graph
object, no open connection. It is handed an id, reads a checkpoint out of
Postgres, and continues a computation another process began, possibly days
ago and possibly on another machine.

**Week 8 replaced this**, exactly as predicted: the approval transaction
enqueues a `resume_investigation` job and `app.worker` claims it. The body it
calls is `InvestigationRunner.resume`, unchanged — the queue changed *who*
triggers the resume, not what resuming is, which is the clearest evidence that
week 7 drew the boundary in the right place.

Kept for `--show-state`, which prints a checkpoint without advancing it. That
has no HTTP or queue equivalent and is the fastest way to see that a paused
run is really just rows.

The LLM here is a stub with **no responses queued**, deliberately. Everything
past the interrupt is meant to be deterministic, so if resuming ever tries to
call a model this script fails loudly instead of quietly succeeding for the
wrong reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from uuid import UUID

from app.agents.composition import investigation_runner
from app.config import get_settings
from app.domain.errors import AppError
from app.infrastructure.db.engine import create_db_engine
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.logging import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("investigation_id", type=UUID)
    parser.add_argument(
        "--show-state",
        action="store_true",
        help="Print the checkpointed state without advancing the graph.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    engine = create_db_engine(settings)

    try:
        # An empty stub: nothing after the approval interrupt may call a model.
        with investigation_runner(settings=settings, engine=engine, llm=StubLLM([])) as runner:
            if args.show_state:
                state = runner.snapshot(args.investigation_id)
                if state is None:
                    print("no checkpoint exists for this investigation", file=sys.stderr)
                    return 1
                print(state.model_dump_json(indent=2))
                return 0

            outcome = runner.resume(args.investigation_id)
    except AppError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print(
        json.dumps(
            {
                "investigation_id": str(outcome.investigation_id),
                "resumed_to": outcome.state.current_node,
                "execution_id": str(outcome.state.execution_id)
                if outcome.state.execution_id
                else None,
                "approved_plan_version_id": str(outcome.state.approved_plan_version_id)
                if outcome.state.approved_plan_version_id
                else None,
                # Week 10: the resumed graph does not stop at training any
                # more, it collects the evidence too. Reported because "it
                # resumed and trained" and "it resumed, trained and produced
                # citable evidence" are different outcomes, and the second is
                # the one the product is about.
                "evidence_count": outcome.state.evidence_count,
                # Week 11: the graph now runs all the way to a verdict and,
                # where the budget and the evidence allow, a final decision.
                # `revision_count` says how many times it looped before
                # getting there.
                "skeptic_verdict": outcome.state.skeptic_verdict,
                "revision_count": outcome.state.revision_count,
                "errors": list(outcome.error_codes),
            },
            indent=2,
        )
    )
    return 1 if outcome.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
