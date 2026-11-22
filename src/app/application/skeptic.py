"""Judging one execution: the use case behind the `skeptic` node.

`hld.md` §4.3 labels `skeptic` "deterministic checks, **LLM narration only**",
and this service is exactly that split, structurally. `evaluate` never
imports an LLM adapter and cannot be handed one — there is no parameter for
it — so the verdict is provably a function of evidence rows, not of a model's
mood. Narration is a second, separate, optional call: `attach_narrative`.

**What this service does not do is derive numbers.** Every payload it reads —
`MODEL_COMPARISON`, `MODEL_PERFORMANCE`, `LEAKAGE_SIGNAL`, `DATASET_PROFILE`
— was computed once, in week 10, and is immutable evidence by the time this
runs. `evaluate` assembles a `SkepticContext` from what already exists and
hands it to `domain/skeptic.py`, which is where every actual judgement is
made and where every judgement is unit-tested without a database.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.domain.entities import Evidence, SkepticReport, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.plan_spec import PlanSpec
from app.domain.repositories import (
    EvidenceRepository,
    ExecutionRepository,
    InvestigationRepository,
    PlanRepository,
    ProjectRepository,
    SkepticReportRepository,
    UnitOfWork,
)
from app.domain.skeptic import POLICY_VERSION, SkepticContext, decide_verdict, run_checks


@dataclass(frozen=True)
class SkepticEvaluation:
    report: SkepticReport
    #: True when this execution had already been judged. At-least-once
    #: delivery makes this a normal outcome — the same vocabulary week 9's
    #: `ExecutionResult` and week 10's `EvidenceCollection` use.
    was_replayed: bool = False


class SkepticService:
    def __init__(
        self,
        *,
        evidence: EvidenceRepository,
        executions: ExecutionRepository,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        projects: ProjectRepository,
        reports: SkepticReportRepository,
        uow: UnitOfWork,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._evidence = evidence
        self._executions = executions
        self._investigations = investigations
        self._plans = plans
        self._projects = projects
        self._reports = reports
        self._uow = uow
        self._now = clock or (lambda: datetime.now(UTC))

    # --- the use case ---------------------------------------------------------

    def evaluate(self, execution_id: UUID) -> SkepticEvaluation:
        """Run every check, decide the verdict, and write the report. Idempotent."""
        existing = self._reports.get_for_execution(execution_id)
        if existing is not None:
            return SkepticEvaluation(report=existing, was_replayed=True)

        execution = self._executions.get(execution_id)
        if execution is None:
            raise NotFoundError("execution not found")

        investigation = self._investigations.get(execution.investigation_id)
        if investigation is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("investigation not found")

        version = self._plans.get_version(execution.plan_version_id)
        if version is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("the approved plan version no longer exists")
        plan = PlanSpec.model_validate(version.spec)

        ctx = self._context_for(
            investigation_id=investigation.id,
            execution_id=execution_id,
            plan=plan,
            time_column=(investigation.problem_spec or {}).get("time_column"),
        )

        findings = run_checks(ctx)
        verdict = decide_verdict(findings)

        report = SkepticReport(
            id=new_id(),
            investigation_id=investigation.id,
            execution_id=execution_id,
            verdict=verdict,
            findings=[_finding_dict(f) for f in findings],
            policy_version=POLICY_VERSION,
            created_at=self._now(),
        )
        self._reports.add(report)
        self._uow.commit()
        return SkepticEvaluation(report=report)

    def attach_narrative(self, report_id: UUID, narrative: str) -> None:
        """Best-effort. A failed or skipped LLM call never loses the verdict."""
        self._reports.set_narrative(report_id, narrative)
        self._uow.commit()

    # --- reads ------------------------------------------------------------

    def report_for_graph(self, execution_id: UUID) -> SkepticReport:
        """The report for one execution, no ownership walk.

        Called by `revise_plan`, which already holds `execution_id` from
        state and needs no authorization — the worker is trusted, unlike an
        HTTP caller, and the graph reached this point only because `skeptic`
        already ran for this exact execution.
        """
        report = self._reports.get_for_execution(execution_id)
        if report is None:
            raise NotFoundError("no skeptic report exists for this execution")
        return report

    def list_for_investigation(self, *, investigation_id: UUID, user: User) -> list[SkepticReport]:
        self._authorized_investigation(investigation_id, user)
        return self._reports.list_for_investigation(investigation_id)

    def _authorized_investigation(self, investigation_id: UUID, user: User) -> None:
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("investigation not found")

    # --- internals ------------------------------------------------------------

    def _context_for(
        self, *, investigation_id: UUID, execution_id: UUID, plan: PlanSpec, time_column: Any
    ) -> SkepticContext:
        rows = self._evidence.list_for_investigation(investigation_id)

        def scoped(kind: str) -> Evidence | None:
            return next(
                (r for r in rows if r.kind == kind and r.execution_id == execution_id), None
            )

        comparison = scoped("MODEL_COMPARISON")
        performance = [
            r for r in rows if r.kind == "MODEL_PERFORMANCE" and r.execution_id == execution_id
        ]
        candidate_performance = next(
            (r for r in performance if r.payload.get("experiment_kind") == "CANDIDATE"), None
        )
        baseline_performance = next(
            (r for r in performance if r.payload.get("experiment_kind") == "BASELINE"), None
        )
        leakage_signals = tuple(r for r in rows if r.kind == "LEAKAGE_SIGNAL")
        profile = next((r for r in rows if r.kind == "DATASET_PROFILE"), None)

        return SkepticContext(
            investigation_id=investigation_id,
            plan=plan,
            time_column=str(time_column) if time_column else None,
            comparison=comparison,
            candidate_performance=candidate_performance,
            baseline_performance=baseline_performance,
            leakage_signals=leakage_signals,
            profile=profile,
        )


def _finding_dict(finding: Any) -> dict[str, Any]:
    """A `SkepticFinding` as JSON, the shape `skeptic_reports.findings` stores.

    A plain function rather than a method on `SkepticFinding` itself: that
    dataclass lives in `domain/skeptic.py`, which must not know this table's
    column shape any more than `PlanSpec` knows `plan_versions.spec`'s.
    """
    return {
        "check": finding.check,
        "code": finding.code,
        "severity": finding.severity,
        "message": finding.message,
        "evidence_id": str(finding.evidence_id) if finding.evidence_id else None,
        "detail": finding.detail,
    }
