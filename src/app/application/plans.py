"""Investigations, planning and approval.

The human-in-the-loop story, which is one of the two reasons ADR-003 chose a
declarative plan over generated code: a reviewer can only meaningfully approve
an artifact they can read, and "approve this regenerated Python" is theatre.

Three responsibilities, deliberately in one service because they are one use
case seen from three angles:

- **Create an investigation** — a question asked of one dataset version, with
  a `ProblemSpec` validated against that version's profile before anything
  else happens.
- **Plan** — call the planner, validate what it returns, store the proposals
  as version 1 of a plan each.
- **Approve or reject** — the gate. Approval is the only transition with an
  audit obligation, and the database enforces most of it.

What this service does *not* do is decide whether a plan is good. That is
`ml/plan_validation.py`, and it has already run by the time anything is
stored. A plan with validation errors is never written as PROPOSED, so the
approval endpoint cannot be handed one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.domain.entities import (
    DatasetFinding,
    Investigation,
    Plan,
    PlanVersion,
    User,
)
from app.domain.errors import ConflictError, InvalidInputError, NotFoundError
from app.domain.ids import new_id
from app.domain.plan_spec import PlanSpec
from app.domain.plan_validation import LeakageSummary
from app.domain.planning import PlannerPort, PlannerRejectedError
from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.domain.repositories import (
    DatasetRepository,
    InvestigationRepository,
    PlanRepository,
    ProfileRepository,
    ProjectRepository,
    UnitOfWork,
)

# Findings at this severity block a plan outright (`ml/plan_validation.py`).
_BLOCKING_SEVERITY = "critical"
_ADVISORY_SEVERITY = "warning"


@dataclass(frozen=True)
class PlannedInvestigation:
    investigation: Investigation
    plans: list[tuple[Plan, PlanVersion]]


class PlanService:
    def __init__(
        self,
        *,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        datasets: DatasetRepository,
        profiles: ProfileRepository,
        projects: ProjectRepository,
        uow: UnitOfWork,
        planner: PlannerPort | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._investigations = investigations
        self._plans = plans
        self._datasets = datasets
        self._profiles = profiles
        self._projects = projects
        self._uow = uow
        self._planner = planner
        self._now = clock or (lambda: datetime.now(UTC))

    # --- investigations -------------------------------------------------------

    def create_investigation(
        self,
        *,
        dataset_version_id: UUID,
        user: User,
        user_request: str,
        task_type: str,
        target: str,
        time_column: str | None = None,
    ) -> Investigation:
        """Open an investigation, with a validated problem spec.

        The spec is validated here rather than at planning time on purpose: a
        target that does not exist is a caller error worth rejecting at the
        cheapest possible moment, and it means every downstream step can
        assume the spec matches the data.

        Week 7 replaces the explicit `task_type`/`target` arguments with the
        `understand_problem` LLM node — which will call the same validator,
        because the contract already exists.
        """
        version = self._authorized_version(dataset_version_id, user)
        profile = self._profiles.get_profile(dataset_version_id)
        if profile is None:
            raise InvalidInputError(
                "dataset version has not been profiled yet; an investigation needs a profile"
            )

        spec = validate_against_profile(
            task_type=task_type,
            target=target,
            time_column=time_column,
            profile=profile.profile,
        )

        dataset = self._datasets.get(version.dataset_id)
        if dataset is None:  # pragma: no cover - guarded by _authorized_version
            raise NotFoundError("dataset not found")

        investigation = Investigation(
            id=new_id(),
            project_id=dataset.project_id,
            dataset_version_id=dataset_version_id,
            user_request=user_request.strip(),
            status="CREATED",
            problem_spec={
                "task_type": spec.task_type,
                "target": spec.target,
                "time_column": spec.time_column,
            },
            created_by=user.id,
            created_at=self._now(),
        )
        self._investigations.add(investigation)
        self._uow.commit()
        return investigation

    def get_owned_investigation(self, *, investigation_id: UUID, user: User) -> Investigation:
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            # Missing and foreign collapse to one outcome, as everywhere else.
            raise NotFoundError("investigation not found")
        return investigation

    # --- planning -------------------------------------------------------------

    def generate_plans(self, *, investigation_id: UUID, user: User) -> PlannedInvestigation:
        """Run the planner and store what survives validation.

        **Expensive and LLM-bound**, so like profiling this is written as the
        body of a job handler rather than wired into a request. Week 7's graph
        calls it; week 8's queue schedules it. No HTTP route invokes it.
        """
        if self._planner is None:
            raise InvalidInputError("no planner is configured")

        investigation = self.get_owned_investigation(investigation_id=investigation_id, user=user)
        problem = _problem_from(investigation)
        profile = self._profiles.get_profile(investigation.dataset_version_id)
        if profile is None:
            raise InvalidInputError("dataset version has not been profiled yet")

        findings = self._profiles.list_findings(investigation.dataset_version_id)
        leakage = leakage_summary(findings)

        try:
            outcome = self._planner.generate(
                problem=problem, profile=profile.profile, leakage=leakage
            )
        except PlannerRejectedError as exc:
            # The investigation records that planning failed and why. A failed
            # planner run is a state the user can see and act on, not an
            # exception that disappears into a log.
            self._investigations.set_status(investigation.id, "FAILED")
            self._uow.commit()
            raise InvalidInputError(
                "the planner could not produce a valid plan set",
                details={"issues": [issue.code for issue in exc.issues]},
            ) from exc

        now = self._now()
        stored: list[tuple[Plan, PlanVersion]] = []
        for spec in outcome.plans:
            plan = Plan(id=new_id(), investigation_id=investigation.id, created_at=now)
            version = PlanVersion(
                id=new_id(),
                plan_id=plan.id,
                version=1,
                spec=spec.model_dump(mode="json"),
                status="PROPOSED",
                # The provenance claim. `plan_versions.created_by` is a closed
                # set precisely so "the agent proposed this" and "a human
                # wrote this" stay distinguishable forever.
                created_by="planner_agent",
                created_at=now,
                rationale=outcome.rationale or None,
            )
            self._plans.add_plan(plan)
            self._plans.add_version(version)
            stored.append((plan, version))

        self._investigations.set_status(investigation.id, "AWAITING_APPROVAL")
        # One transaction for every plan plus the status change. A partially
        # written plan set would leave an investigation awaiting approval of
        # proposals that do not all exist.
        self._uow.commit()

        return PlannedInvestigation(investigation=investigation, plans=stored)

    # --- approval -------------------------------------------------------------

    def approve(self, *, plan_version_id: UUID, user: User) -> PlanVersion:
        """The human-in-the-loop gate.

        Deliberately narrow: it approves one specific *version*, not "the
        plan". Approving a plan by id would be ambiguous the moment a revision
        exists, and ambiguity in an audit record is the thing an audit record
        cannot have.
        """
        version, _plan = self._authorized_version_and_plan(plan_version_id, user)

        if version.status == "APPROVED":
            # Idempotent-looking but refused: a second approval would rewrite
            # `approved_at`, quietly changing when a decision was made.
            raise ConflictError("this plan version is already approved")
        if version.status != "PROPOSED":
            raise ConflictError(
                f"only a PROPOSED plan version can be approved (this one is {version.status})"
            )

        now = self._now()
        # Retire any previously approved version of the same plan first.
        # APPROVED -> SUPERSEDED is the one transition the immutability
        # trigger still allows, which is how a revision replaces a plan
        # without anything ever editing an approved row.
        self._plans.supersede_approved(version.plan_id)
        self._plans.approve(plan_version_id, approved_by=user.id, approved_at=now)
        self._uow.commit()

        approved = self._plans.get_version(plan_version_id)
        if approved is None:  # pragma: no cover - just written in this transaction
            raise NotFoundError("plan version not found")
        return approved

    def reject(self, *, plan_version_id: UUID, user: User) -> PlanVersion:
        version, _plan = self._authorized_version_and_plan(plan_version_id, user)
        if version.status != "PROPOSED":
            raise ConflictError(
                f"only a PROPOSED plan version can be rejected (this one is {version.status})"
            )
        self._plans.reject(plan_version_id)
        self._uow.commit()

        rejected = self._plans.get_version(plan_version_id)
        if rejected is None:  # pragma: no cover
            raise NotFoundError("plan version not found")
        return rejected

    def list_plan_versions(self, *, investigation_id: UUID, user: User) -> list[PlanVersion]:
        investigation = self.get_owned_investigation(investigation_id=investigation_id, user=user)
        versions: list[PlanVersion] = []
        for plan in self._plans.list_plans(investigation.id):
            versions.extend(self._plans.list_versions(plan.id))
        return versions

    def get_owned_plan_version(self, *, plan_version_id: UUID, user: User) -> PlanVersion:
        version, _plan = self._authorized_version_and_plan(plan_version_id, user)
        return version

    # --- authorization --------------------------------------------------------

    def _authorized_version_and_plan(
        self, plan_version_id: UUID, user: User
    ) -> tuple[PlanVersion, Plan]:
        """Resolve version -> plan -> investigation -> project -> owner.

        Four hops, every one collapsing to the same `NotFoundError`. The chain
        is long because the ownership root is `projects.owner_id` and nothing
        below it denormalises the owner — a deliberate trade recorded in the
        week-4 notes: fewer round trips would mean a denormalised owner and a
        composite foreign key to keep it honest.
        """
        version = self._plans.get_version(plan_version_id)
        if version is None:
            raise NotFoundError("plan version not found")
        plan = self._plans.get_plan(version.plan_id)
        if plan is None:
            raise NotFoundError("plan version not found")
        investigation = self._investigations.get(plan.investigation_id)
        if investigation is None:
            raise NotFoundError("plan version not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("plan version not found")
        return version, plan

    def _authorized_version(self, dataset_version_id: UUID, user: User):  # type: ignore[no-untyped-def]
        version = self._datasets.get_version(dataset_version_id)
        if version is None:
            raise NotFoundError("dataset version not found")
        dataset = self._datasets.get(version.dataset_id)
        if dataset is None:
            raise NotFoundError("dataset version not found")
        project = self._projects.get(dataset.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("dataset version not found")
        return version


def leakage_summary(findings: list[DatasetFinding]) -> LeakageSummary:
    """Reduce stored findings to what plan validation needs.

    Only leakage codes count. A `HIGH_MISSING_RATE` finding is a data-quality
    note, and treating every critical finding as a leakage block would reject
    plans for reasons that have nothing to do with leakage — which is how a
    precise control turns into an unusable one.
    """
    critical: set[str] = set()
    warning: set[str] = set()
    for finding in findings:
        if not finding.code.startswith("LEAKAGE_") or finding.column_name is None:
            continue
        if finding.severity == _BLOCKING_SEVERITY:
            critical.add(finding.column_name)
        elif finding.severity == _ADVISORY_SEVERITY:
            warning.add(finding.column_name)
    return LeakageSummary(critical_columns=frozenset(critical), warning_columns=frozenset(warning))


def _problem_from(investigation: Investigation) -> ProblemSpec:
    spec: dict[str, Any] = investigation.problem_spec or {}
    if not spec:
        raise InvalidInputError("investigation has no problem spec")
    return ProblemSpec(
        task_type=spec["task_type"],
        target=spec["target"],
        time_column=spec.get("time_column"),
    )


def parse_stored_spec(spec: dict[str, Any]) -> PlanSpec:
    """Re-parse a stored plan document.

    Used by the executor and by tests. Kept as a named function rather than an
    inline `model_validate` so the one place a historical spec is re-read has
    somewhere to grow a version shim when `PLAN_SPEC_VERSION` moves.
    """
    return PlanSpec.model_validate(spec)
