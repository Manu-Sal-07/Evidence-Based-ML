"""Reaching one final answer: the use case behind the `decide` node.

`hld.md` §4.3: "deterministic inputs, LLM narration." The recommendation and
its confidence are computed by `domain/decision.py` from the verdict alone,
before an LLM is ever called — this service could write a complete,
meaningful `decisions` row with no model at all, and on a total narration
failure it does exactly that.

**Why a failed narration degrades instead of failing the node.** `generate_plans`
parks the investigation in `NEEDS_LLM` on a provider outage, because a plan
literally does not exist without the model. A decision is different: the
deterministic half has already produced the substantive answer — what to do,
and how confidently — by the time narration is even attempted. Parking here
would withhold that answer from the user until the provider recovers, for the
sake of a paragraph of prose. Writing the row with a plain deterministic
fallback and empty prose fields is strictly better, and it is the same
argument `hld.md` §6 makes for the LLM-provider failure row generally: "the
product's core value survives a total LLM outage."
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

from app.domain.decision import (
    DecisionNarratorPort,
    DecisionRejectedError,
    confidence_for,
    recommendation_for,
)
from app.domain.entities import Decision, SkepticReport, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.llm import LLMError, LLMUnavailableError
from app.domain.plan_spec import PlanSpec
from app.domain.repositories import (
    DecisionRepository,
    EvidenceRepository,
    ExecutionRepository,
    InvestigationRepository,
    PlanRepository,
    ProjectRepository,
    SkepticReportRepository,
    UnitOfWork,
)

_FALLBACK_REASONING = (
    "Automated narration was unavailable for this decision; the recommendation and "
    "confidence below are computed directly from the Skeptic's verdict."
)


class DecisionService:
    def __init__(
        self,
        *,
        decisions: DecisionRepository,
        evidence: EvidenceRepository,
        executions: ExecutionRepository,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        projects: ProjectRepository,
        reports: SkepticReportRepository,
        uow: UnitOfWork,
        narrator: DecisionNarratorPort | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._decisions = decisions
        self._evidence = evidence
        self._executions = executions
        self._investigations = investigations
        self._plans = plans
        self._projects = projects
        self._reports = reports
        self._uow = uow
        self._narrator = narrator
        self._now = clock or (lambda: datetime.now(UTC))

    # --- the use case ---------------------------------------------------------

    def decide(self, investigation_id: UUID) -> Decision:
        """Reach the investigation's one final answer. Idempotent.

        `decisions.investigation_id` is `UNIQUE` — there is exactly one
        decision no matter how many times the plan was revised — so a
        replayed `decide` node returns the row already written rather than
        attempting a second one. The status write below runs on *both*
        paths, fresh and replayed: it is a plain overwrite with no side
        effect to duplicate, so replaying it costs nothing, and it is the
        backstop for a worker that wrote the decision and died before
        marking the investigation `COMPLETED`.
        """
        existing = self._decisions.get_for_investigation(investigation_id)
        if existing is not None:
            self._investigations.set_status(investigation_id, "COMPLETED")
            self._uow.commit()
            return existing

        reports = self._reports.list_for_investigation(investigation_id)
        if not reports:  # pragma: no cover - the graph never reaches decide without one
            raise NotFoundError("no skeptic report exists for this investigation yet")
        latest = reports[-1]

        execution = self._executions.get(latest.execution_id)
        if execution is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("execution not found")
        version = self._plans.get_version(execution.plan_version_id)
        if version is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("the judged plan version no longer exists")
        plan = PlanSpec.model_validate(version.spec)

        recommendation = recommendation_for(latest.verdict, plan.model.model_key)
        confidence = confidence_for(latest.verdict)

        evidence_rows = self._evidence.list_for_investigation(investigation_id)
        valid_ids = frozenset(row.id for row in evidence_rows)

        reasoning, tradeoffs, limitations, next_steps, cited = self._narrate(
            reports=reports,
            recommendation=recommendation,
            evidence_rows=[
                {"id": str(row.id), "kind": row.kind, "payload": row.payload}
                for row in evidence_rows
            ],
            valid_ids=valid_ids,
        )

        decision = Decision(
            id=new_id(),
            investigation_id=investigation_id,
            recommendation=recommendation,
            confidence=confidence,
            reasoning=reasoning,
            tradeoffs=tradeoffs,
            limitations=limitations,
            next_steps=next_steps,
            cited_evidence=cited,
            created_at=self._now(),
        )
        self._decisions.add(decision)
        self._investigations.set_status(investigation_id, "COMPLETED")
        self._uow.commit()
        return decision

    # --- reads ------------------------------------------------------------

    def get_for_investigation(self, *, investigation_id: UUID, user: User) -> Decision | None:
        self._authorized_investigation(investigation_id, user)
        return self._decisions.get_for_investigation(investigation_id)

    def _authorized_investigation(self, investigation_id: UUID, user: User) -> None:
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("investigation not found")

    # --- internals ------------------------------------------------------------

    def _narrate(
        self,
        *,
        reports: list[SkepticReport],
        recommendation: str,
        evidence_rows: list[dict[str, object]],
        valid_ids: frozenset[UUID],
    ) -> tuple[str, list[str], list[str], list[str], list[UUID]]:
        if self._narrator is None:
            return _FALLBACK_REASONING, [], [], [], []

        latest = reports[-1]
        try:
            outcome = self._narrator.narrate(
                verdict=latest.verdict,
                recommendation=recommendation,
                findings=latest.findings,
                evidence_summaries=evidence_rows,
                valid_evidence_ids=valid_ids,
            )
        except LLMUnavailableError:
            # Retryable in principle, but not worth retrying *here*: the
            # deterministic answer is already known, and parking the whole
            # investigation to wait for prose would withhold it for no gain.
            # `application/` logs nothing (that boundary belongs to `agents/`
            # and `api/`); the caller sees the degradation in the empty
            # prose fields and can log it with whatever context it holds.
            return _FALLBACK_REASONING, [], [], [], []
        except (DecisionRejectedError, LLMError):
            return _FALLBACK_REASONING, [], [], [], []

        narration = outcome.narration
        return (
            narration.reasoning,
            narration.tradeoffs,
            narration.limitations,
            narration.next_steps,
            narration.cited_evidence,
        )
