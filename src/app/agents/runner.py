"""Starting and resuming a graph run.

The two halves of `hld.md` §4.4, and the reason they are two functions rather
than one is the whole point of week 7: **they run in different processes.**

    start_investigation()          resume_investigation()
    ─────────────────────          ──────────────────────
    worker A                       worker B, days later,
    runs the graph to the          possibly a different
    interrupt, writes the          deployment. Loads the
    checkpoint, exits.             checkpoint. Continues.

Nothing is shared between them but Postgres. No queue yet — week 8 adds the
job that triggers the resume; today `scripts/resume_investigation.py` stands
in, exactly as `scripts/profile_dataset_version.py` stood in for the profiling
job in week 4. The stand-in is not a simplification of the hard part: the hard
part is that the second process can reconstruct a paused run from rows alone,
and that is just as true whether a script or a worker calls it.

**Resume must be idempotent** (ADR-006). A redelivered job re-enters a node
that may have partially completed, so `execute_plan` writing
`executions.started_at` uses `coalesce` and never overwrites the first value.
Week 9, which does real work there, inherits that requirement rather than
discovering it.

**Why this lives in `agents/` and not `application/`.** It was written in
`application/` first, and import-linter refused it: the runner imports the
compiled graph, the graph imports LangGraph, and so `application` acquired a
transitive dependency on both the framework and `infrastructure.logging`.
ADR-006 is explicit — "the framework is a dependency in `agents/` only" — so
the runner belongs on the framework side of that line. The composition root (a
worker, or `scripts/run_investigation.py`) is what puts `agents` and
`application` together; neither layer reaches for the other's dependencies.
Same correction as week 6's `PlannerPort`, caught the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.agents.graph import build_graph, thread_config
from app.agents.state import InvestigationState
from app.application.plans import PlanService
from app.domain.errors import ConflictError, InvalidInputError, NotFoundError
from app.infrastructure.logging import get_logger

if TYPE_CHECKING:
    from langgraph.checkpoint.postgres import PostgresSaver

    from app.agents.nodes import NodeContext

_log = get_logger("app.agents.runner")


@dataclass(frozen=True)
class RunOutcome:
    """Where a graph run stopped, and why."""

    investigation_id: UUID
    # True when the run stopped at the approval interrupt rather than at END.
    # The caller uses this to decide whether to mark the investigation
    # AWAITING_APPROVAL or to treat the run as finished.
    paused_for_approval: bool
    state: InvestigationState
    # Populated when a node recorded a failure. Non-empty means the run ended
    # early, and the codes say which node and why.
    error_codes: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        return bool(self.error_codes)


class InvestigationRunner:
    """Drives the graph. Owned by the worker, never by a request."""

    def __init__(
        self,
        *,
        context: NodeContext,
        checkpointer: PostgresSaver,
        session_factory: Callable[[], Session],
        plan_service_factory: Callable[[Session], PlanService],
    ) -> None:
        self._graph = build_graph(context, checkpointer)
        self._session_factory = session_factory
        self._plan_service_factory = plan_service_factory

    def start(self, investigation_id: UUID) -> RunOutcome:
        """Run from the beginning to the approval interrupt.

        The initial state is assembled from the investigation row rather than
        passed in, so a caller cannot start a graph against ids that disagree
        with the database — the kind of mismatch that would only surface as a
        confusing failure two nodes later.
        """
        with self._session_factory() as session:
            service = self._plan_service_factory(session)
            investigation = service.investigation_for_graph(investigation_id)

        initial = InvestigationState(
            investigation_id=investigation.id,
            dataset_version_id=investigation.dataset_version_id,
            project_id=investigation.project_id,
            user_id=investigation.created_by,
            user_request=investigation.user_request,
            revision_count=investigation.revision_count,
        )

        self._set_status(investigation_id, "PLANNING")
        self._graph.invoke(initial, config=thread_config(investigation_id))
        return self._outcome(investigation_id)

    def resume(self, investigation_id: UUID) -> RunOutcome:
        """Continue a paused run in whatever process happens to be running.

        `invoke(None, config=...)` is LangGraph's resume: passing `None` as
        the input means "do not seed state, load it from the checkpoint and
        carry on from where you stopped". That single call is what the whole
        week is built around, and it works only because every node re-fetches
        and nothing unserializable ever entered state.
        """
        snapshot = self._graph.get_state(thread_config(investigation_id))
        if not snapshot.created_at:
            raise NotFoundError("no checkpoint exists for this investigation")
        if not snapshot.next:
            # `next` is empty when the graph ran to END. Resuming would
            # silently do nothing and report success, which is worse than
            # refusing — the caller would believe work happened.
            raise ConflictError("this investigation's graph has already completed")

        # The approved plan and its execution are read from the database and
        # merged into state, because they were created by the *approval*,
        # which happened in the API process long after this checkpoint was
        # written. This is the one place state is updated from outside the
        # graph, and it is exactly the handoff §4.4 describes.
        self._graph.update_state(
            thread_config(investigation_id), self._approval_delta(investigation_id)
        )

        _log.info(
            "graph.resume",
            investigation_id=str(investigation_id),
            resuming_at=list(snapshot.next),
        )
        self._graph.invoke(None, config=thread_config(investigation_id))
        return self._outcome(investigation_id)

    def snapshot(self, investigation_id: UUID) -> InvestigationState | None:
        """Read a paused run's state without advancing it.

        Used by tests and by the resume script to prove the checkpoint is
        real. Deliberately read-only: inspecting a paused investigation must
        never nudge it forward.
        """
        snapshot = self._graph.get_state(thread_config(investigation_id))
        if not snapshot.created_at:
            return None
        return InvestigationState.model_validate(snapshot.values)

    # --- internals ------------------------------------------------------------

    def _approval_delta(self, investigation_id: UUID) -> dict[str, Any]:
        with self._session_factory() as session:
            service = self._plan_service_factory(session)
            approved = service.approved_plan_version_for(investigation_id)
            if approved is None:
                raise InvalidInputError(
                    "cannot resume: no plan version has been approved for this investigation"
                )
            execution = service.execution_for_plan_version(approved.id)

        return {
            "approved_plan_version_id": approved.id,
            "execution_id": execution.id if execution else None,
        }

    def _outcome(self, investigation_id: UUID) -> RunOutcome:
        snapshot = self._graph.get_state(thread_config(investigation_id))
        state = InvestigationState.model_validate(snapshot.values)
        codes = tuple(error.code for error in state.errors)

        paused = bool(snapshot.next) and not codes
        if codes:
            # A retryable failure is a provider outage, and ADR-010 parks the
            # investigation in NEEDS_LLM so the same checkpoint can resume
            # cleanly later. Anything else is a genuine failure.
            retryable = any(error.retryable for error in state.errors)
            self._set_status(investigation_id, "NEEDS_LLM" if retryable else "FAILED")
        elif paused:
            self._set_status(investigation_id, "AWAITING_APPROVAL")

        return RunOutcome(
            investigation_id=investigation_id,
            paused_for_approval=paused,
            state=state,
            error_codes=codes,
        )

    def _set_status(self, investigation_id: UUID, status: str) -> None:
        with self._session_factory() as session:
            service = self._plan_service_factory(session)
            service.set_investigation_status(investigation_id, status)
