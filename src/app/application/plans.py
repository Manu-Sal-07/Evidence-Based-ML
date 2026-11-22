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

from app.application.audit import AuditTrail
from app.domain.entities import (
    AuditAction,
    DatasetFinding,
    Execution,
    Investigation,
    Plan,
    PlanVersion,
    Project,
    User,
)
from app.domain.errors import ConflictError, InvalidInputError, NotFoundError
from app.domain.ids import new_id
from app.domain.jobs import Job, detect_leakage_job, resume_investigation_job, revise_plan_job
from app.domain.plan_spec import PlanSpec
from app.domain.plan_validation import LeakageSummary
from app.domain.planning import PlannerPort, PlannerRejectedError
from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.domain.repositories import (
    DatasetRepository,
    ExecutionRepository,
    InvestigationRepository,
    JobRepository,
    PlanRepository,
    ProfileRepository,
    ProjectRepository,
    UnitOfWork,
)

# Findings at this severity block a plan outright (`ml/plan_validation.py`).
_BLOCKING_SEVERITY = "critical"
_ADVISORY_SEVERITY = "warning"

# D3 (`01 roadmap.md` §2): a human's own revision budget, separate from
# `MAX_REVISIONS` in `agents/nodes.py`. That one bounds the Skeptic's
# automatic loop and is checked in Python before `agents/graph.py` ever routes
# to `revise_plan`; this one is the same shape, checked here before a job is
# ever enqueued, backed by `investigations_human_revision_count_check` for the
# same reason its sibling constraint exists — a bound enforced only in Python
# is a bound until a bug removes it.
MAX_HUMAN_REVISIONS = 2


@dataclass(frozen=True)
class GraphPlanningResult:
    """What the `generate_plans` node needs back.

    Separate from `PlannedInvestigation` because the node stores token counts
    in graph state and the HTTP path has no use for them — and one shape
    serving both would put fields in state that nothing reads.
    """

    plans: list[tuple[Plan, PlanVersion]]
    attempts: int
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class GraphRevisionResult:
    """What the `revise_plan` node needs back.

    One version, not a list: a revision replaces the single candidate that
    was judged, not the whole proposed set. `revision_count` is the
    database's own value after the increment — `agents/state.py`'s cache is
    filled from this, never the other way round.
    """

    version: PlanVersion
    revision_count: int
    attempts: int
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class PlannedInvestigation:
    investigation: Investigation
    plans: list[tuple[Plan, PlanVersion]]


@dataclass(frozen=True)
class CreatedInvestigation:
    """An investigation and the job that will run it.

    The job comes back rather than being stashed on the service, so the route
    has something concrete to put in its 202 and so this method stays free of
    per-call state. A service that remembered its last result would be a
    service that cannot be shared between two requests.
    """

    investigation: Investigation
    job: Job


@dataclass(frozen=True)
class HumanRevisionResult:
    """What `apply_human_revision` wrote — the job handler's return value.

    No `job` field, unlike `ApprovalResult`: a revision does not itself
    resume an execution or start anything further. The investigation was
    already `AWAITING_APPROVAL` before the request and stays there; only a
    later `approve()` on the new version enqueues anything.
    """

    version: PlanVersion
    human_revision_count: int


@dataclass(frozen=True)
class ApprovalResult:
    """What the approval transaction wrote: the third write, made visible.

    `job` is optional only because `approve` tolerates a plan version whose
    investigation has vanished — which no route can produce, and which the
    method already handled before the queue existed.
    """

    version: PlanVersion
    job: Job | None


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
        # Required, not optional. It was optional first, and the API forgot to
        # pass it — so approvals silently committed with no execution to
        # resume into, and every graph test that depended on one failed a long
        # way from the cause. An optional dependency that silently changes
        # behaviour is worse than a constructor argument nobody can forget.
        executions: ExecutionRepository,
        # Required for the same reason `executions` is — see above. The bug
        # this prevents is "approval returns 202 and nothing ever resumes".
        jobs: JobRepository,
        # Required, for the reason the two comments above give. The worker
        # passes one too, though nothing it calls writes an audit row: a
        # service that audits only when its caller remembered to ask is a
        # service whose audit trail has holes nobody can see.
        audit: AuditTrail,
        planner: PlannerPort | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._audit = audit
        self._investigations = investigations
        self._plans = plans
        self._datasets = datasets
        self._profiles = profiles
        self._projects = projects
        self._executions = executions
        self._jobs = jobs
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
    ) -> CreatedInvestigation:
        """Open an investigation, with a validated problem spec.

        The spec is validated here rather than at planning time on purpose: a
        target that does not exist is a caller error worth rejecting at the
        cheapest possible moment, and it means every downstream step can
        assume the spec matches the data.

        Week 7 replaces the explicit `task_type`/`target` arguments with the
        `understand_problem` LLM node — which will call the same validator,
        because the contract already exists.
        """
        version = self._authorized_version(
            dataset_version_id, user, audit_action="investigation.create"
        )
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
        # The second write of the same transaction. Enqueuing it here rather
        # than after the commit is what makes "an investigation exists" and
        # "something will run it" one fact instead of two that can disagree.
        #
        # **This enqueues leakage detection, not the graph** — changed in week
        # 12.5. The graph's `investigate_dataset` node *reads* leakage
        # findings rather than computing them, and until now nothing wrote
        # them: `LeakageService.detect` had no caller in `src/`, so the gate
        # in plan validation never fired outside a test. `detect_leakage`
        # runs the detectors and enqueues the graph itself, in one
        # transaction, so the graph can only start once the findings it reads
        # are durable. Detection needs the target, which is why it could not
        # run at upload time beside profiling.
        job = self._jobs.enqueue(
            detect_leakage_job(investigation_id=investigation.id, now=investigation.created_at)
        )
        self._audit.record(
            "investigation.create",
            resource_type="investigation",
            actor_user_id=user.id,
            resource_id=investigation.id,
            details={"dataset_version_id": str(dataset_version_id)},
        )
        self._uow.commit()
        return CreatedInvestigation(investigation=investigation, job=job)

    def get_owned_investigation(self, *, investigation_id: UUID, user: User) -> Investigation:
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            # Missing and foreign collapse to one outcome, as everywhere else.
            raise NotFoundError("investigation not found")
        return investigation

    def list_for_project(self, *, project_id: UUID, user: User) -> list[Investigation]:
        """Every investigation run against a project, for the frontend's
        project detail page — the same ownership-then-list shape as
        `DatasetService.list_for_project`.
        """
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("project not found")
        return self._investigations.list_for_project(project_id)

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
        for index, spec in enumerate(outcome.plans):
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
                rationale=outcome.rationale_for(index) or None,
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

    def approve(self, *, plan_version_id: UUID, user: User) -> ApprovalResult:
        """The human-in-the-loop gate.

        Deliberately narrow: it approves one specific *version*, not "the
        plan". Approving a plan by id would be ambiguous the moment a revision
        exists, and ambiguity in an audit record is the thing an audit record
        cannot have.
        """
        version, _plan = self._authorized_version_and_plan(
            plan_version_id, user, audit_action="plan.approve"
        )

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

        # `hld.md` §4.4 specifies approval as ONE transaction: approve the
        # plan, insert the execution, enqueue the resume. The enqueue is
        # week 8's queue; the first two are here, and they commit together.
        #
        # That matters more than it looks. If the execution were written in a
        # second transaction, an approval could commit with nothing to resume
        # into — a plan marked APPROVED and therefore immutable, pointing at
        # no run, which no retry can repair because the plan can never be
        # re-approved.
        plan = self._plans.get_plan(version.plan_id)
        investigation = self._investigations.get(plan.investigation_id) if plan else None
        resume_job: Job | None = None
        if investigation is not None:
            self._executions.add(
                Execution(
                    id=new_id(),
                    investigation_id=investigation.id,
                    plan_version_id=plan_version_id,
                    project_id=investigation.project_id,
                    status="CREATED",
                    # Derived from the plan version, not random: approving the
                    # same version twice must collide on the unique index
                    # rather than produce a second run. The queue redelivers
                    # jobs, and this key is what makes a redelivery harmless.
                    idempotency_key=f"execute:{plan_version_id}",
                    created_at=now,
                )
            )
            # The third write, and the one week 6 left a TODO for. All three
            # commit together or none of them do, which closes a gap that
            # would otherwise be unrecoverable: a plan marked APPROVED is
            # immutable, so an approval that committed without its resume job
            # could never be re-approved to produce one.
            resume_job = self._jobs.enqueue(
                resume_investigation_job(
                    investigation_id=investigation.id,
                    plan_version_id=plan_version_id,
                    now=now,
                )
            )
            self._investigations.set_status(investigation.id, "EXECUTING")

        # The fourth write of the one transaction. An approval that committed
        # without its record would be the exact "I never approved that" this
        # table exists to answer.
        self._audit.record(
            "plan.approve",
            resource_type="plan_version",
            actor_user_id=user.id,
            resource_id=plan_version_id,
        )
        self._uow.commit()

        approved = self._plans.get_version(plan_version_id)
        if approved is None:  # pragma: no cover - just written in this transaction
            raise NotFoundError("plan version not found")
        return ApprovalResult(version=approved, job=resume_job)

    def reject(self, *, plan_version_id: UUID, user: User) -> PlanVersion:
        version, _plan = self._authorized_version_and_plan(
            plan_version_id, user, audit_action="plan.reject"
        )
        if version.status != "PROPOSED":
            raise ConflictError(
                f"only a PROPOSED plan version can be rejected (this one is {version.status})"
            )
        self._plans.reject(plan_version_id)
        self._audit.record(
            "plan.reject",
            resource_type="plan_version",
            actor_user_id=user.id,
            resource_id=plan_version_id,
        )
        self._uow.commit()

        rejected = self._plans.get_version(plan_version_id)
        if rejected is None:  # pragma: no cover
            raise NotFoundError("plan version not found")
        return rejected

    def request_revision(
        self, *, plan_version_id: UUID, user: User, requested_change: str, reason: str
    ) -> Job:
        """The HTTP half of week 13's Engineer Override.

        Everything here is a cheap, synchronous check — ownership, status, the
        baseline restriction, the human revision budget — and none of it calls
        an LLM. `CLAUDE.md` §6 forbids expensive work inside a request, so the
        actual revision happens in `apply_human_revision`, run by the
        `revise_plan` job this method enqueues.

        **Candidates only, not the baseline.** `ExecutionService._find_baseline`
        resolves an investigation's baseline by scanning every non-`REJECTED`
        version of every plan for one with `is_baseline=True` — including a
        `SUPERSEDED` one. If this endpoint revised a baseline into a
        non-baseline replacement (which every other revision path in this
        codebase is required to produce), `_find_baseline` would silently fall
        back to the original, just-superseded baseline version, reviving a
        plan the human explicitly replaced. Restricting revision to candidates
        keeps the baseline what it has always been: proposed once, fixed, and
        always the floor a candidate is measured against.
        """
        version, plan = self._authorized_version_and_plan(
            plan_version_id, user, audit_action="plan.revise"
        )
        if version.status != "PROPOSED":
            raise ConflictError(
                f"only a PROPOSED plan version can be revised (this one is {version.status})"
            )
        if parse_stored_spec(version.spec).is_baseline:
            raise InvalidInputError(
                "the baseline plan cannot be revised; it is the fixed floor every "
                "candidate is measured against — reject it and open a new "
                "investigation if a different baseline model is needed"
            )

        investigation = self._investigations.get(plan.investigation_id)
        if investigation is None:  # pragma: no cover - a plan cannot outlive its investigation
            raise NotFoundError("plan version not found")
        if investigation.human_revision_count >= MAX_HUMAN_REVISIONS:
            raise ConflictError(
                "this investigation has used its human revision budget for this plan"
            )

        job = self._jobs.enqueue(
            revise_plan_job(
                plan_version_id=plan_version_id,
                requested_change=requested_change.strip(),
                reason=reason.strip(),
                now=self._now(),
            )
        )
        # The request is audited, not its text. `requested_change` is free
        # text a user typed, already stored on the job for the one consumer
        # that needs it; copying it into an append-only table would make it
        # impossible ever to remove.
        self._audit.record(
            "plan.revise",
            resource_type="plan_version",
            actor_user_id=user.id,
            resource_id=plan_version_id,
            details={"job_id": str(job.id)},
        )
        self._uow.commit()
        return job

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
        self, plan_version_id: UUID, user: User, *, audit_action: AuditAction | None = None
    ) -> tuple[PlanVersion, Plan]:
        """Resolve version -> plan -> investigation -> project -> owner.

        Four hops, every one collapsing to the same `NotFoundError`. The chain
        is long because the ownership root is `projects.owner_id` and nothing
        below it denormalises the owner — a deliberate trade recorded in the
        week-4 notes: fewer round trips would mean a denormalised owner and a
        composite foreign key to keep it honest.

        `audit_action` is passed by state-changing callers only, and turns a
        refusal into a committed DENIED row before the 404 is raised — see
        `DatasetService._owned_dataset` for why reads are not audited.
        """
        version = self._plans.get_version(plan_version_id)
        plan = self._plans.get_plan(version.plan_id) if version is not None else None
        investigation = (
            self._investigations.get(plan.investigation_id) if plan is not None else None
        )
        project = (
            self._projects.get(investigation.project_id) if investigation is not None else None
        )
        if version is None or plan is None or project is None or project.owner_id != user.id:
            self._deny(audit_action, "plan_version", plan_version_id, user, found=project)
            raise NotFoundError("plan version not found")
        return version, plan

    def _authorized_version(  # type: ignore[no-untyped-def]
        self, dataset_version_id: UUID, user: User, *, audit_action: AuditAction | None = None
    ):
        version = self._datasets.get_version(dataset_version_id)
        dataset = self._datasets.get(version.dataset_id) if version is not None else None
        project = self._projects.get(dataset.project_id) if dataset is not None else None
        if version is None or project is None or project.owner_id != user.id:
            self._deny(audit_action, "dataset_version", dataset_version_id, user, found=project)
            raise NotFoundError("dataset version not found")
        return version

    def _deny(
        self,
        action: AuditAction | None,
        resource_type: str,
        resource_id: UUID,
        user: User,
        *,
        found: Project | None,
    ) -> None:
        """Commit a DENIED row for a state-changing caller; a no-op for a read.

        `reason` separates a probe for an id that does not exist from an
        attempt on one that belongs to someone else. The client gets one 404
        for both — only this row knows the difference.
        """
        if action is None:
            return
        self._audit.deny(
            action,
            resource_type=resource_type,
            actor_user_id=user.id,
            resource_id=resource_id,
            details={"reason": "not_found" if found is None else "foreign"},
        )

    # --- graph-facing accessors -----------------------------------------------
    #
    # The graph runs in a worker, on behalf of an investigation rather than a
    # request, so these skip the per-user ownership walk the HTTP paths use.
    # That is safe only because reaching them requires a worker context: no
    # route can call them, since `get_plan_service` wires no planner and these
    # take no `User` to authorize against. The `_for_graph` naming keeps that
    # obvious at every call site.

    def investigation_id_for_plan_version(self, plan_version_id: UUID) -> UUID | None:
        """Which investigation a version belongs to — for attributing the
        `revise_plan` job's cost in `agent_runs` before any of it is spent."""
        version = self._plans.get_version(plan_version_id)
        plan = self._plans.get_plan(version.plan_id) if version is not None else None
        return plan.investigation_id if plan is not None else None

    def investigation_for_graph(self, investigation_id: UUID) -> Investigation:
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        return investigation

    def profile_for_graph(self, dataset_version_id: UUID) -> dict[str, Any]:
        profile = self._profiles.get_profile(dataset_version_id)
        if profile is None:
            raise InvalidInputError("dataset version has not been profiled")
        return profile.profile

    def findings_for_graph(self, dataset_version_id: UUID) -> list[DatasetFinding]:
        return self._profiles.list_findings(dataset_version_id)

    def generate_plans_for_graph(
        self, *, investigation_id: UUID, leakage: LeakageSummary
    ) -> GraphPlanningResult:
        """Plan, without the ownership walk, using leakage the graph resolved.

        Takes the summary as an argument rather than re-deriving it: the
        `investigate_dataset` node already computed it and put the column
        names in state, and recomputing here would let the plan be validated
        against a different set of findings than the one the checkpoint
        records.
        """
        if self._planner is None:
            raise InvalidInputError("no planner is configured")

        investigation = self.investigation_for_graph(investigation_id)
        problem = _problem_from(investigation)
        profile = self.profile_for_graph(investigation.dataset_version_id)

        outcome = self._planner.generate(problem=problem, profile=profile, leakage=leakage)

        now = self._now()
        stored: list[tuple[Plan, PlanVersion]] = []
        for index, spec in enumerate(outcome.plans):
            plan = Plan(id=new_id(), investigation_id=investigation.id, created_at=now)
            version = PlanVersion(
                id=new_id(),
                plan_id=plan.id,
                version=1,
                spec=spec.model_dump(mode="json"),
                status="PROPOSED",
                created_by="planner_agent",
                created_at=now,
                rationale=outcome.rationale_for(index) or None,
            )
            self._plans.add_plan(plan)
            self._plans.add_version(version)
            stored.append((plan, version))

        self._investigations.set_status(investigation.id, "AWAITING_APPROVAL")
        self._uow.commit()
        return GraphPlanningResult(
            plans=stored,
            attempts=outcome.attempts,
            prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens,
        )

    def propose_revision_for_graph(
        self, *, investigation_id: UUID, findings: list[dict[str, Any]]
    ) -> GraphRevisionResult:
        """Revise the judged candidate, in response to the Skeptic's findings.

        `hld.md` §4.3: `revise_plan -> AWAIT_APPROVAL`. This is the write half
        of that node: one new `plan_versions` row on the **same plan id** as
        the one just judged, so it is a new version of the same lineage
        rather than a fresh, unrelated proposal — which is what makes
        `plan_versions (plan_id, version)` mean something and what lets a
        human reviewer see "version 2 of the plan they already looked at"
        rather than a plan appearing from nowhere.

        Ends at the same pause `generate_plans_for_graph` parks the graph at.
        A revision goes through the same human approval a first proposal
        does — nothing about being a revision exempts it from review.
        """
        if self._planner is None:
            raise InvalidInputError("no planner is configured")

        investigation = self.investigation_for_graph(investigation_id)
        problem = _problem_from(investigation)
        profile = self.profile_for_graph(investigation.dataset_version_id)

        approved = self.approved_plan_version_for(investigation_id)
        if approved is None:  # pragma: no cover - the graph never reaches revise_plan without one
            raise InvalidInputError("no approved plan version exists to revise")
        previous_plan = parse_stored_spec(approved.spec)

        outcome = self._planner.generate_revision(
            problem=problem,
            profile=profile,
            previous_plan=previous_plan,
            findings=findings,
        )

        now = self._now()
        # Retire the version just judged first — the same order `approve`
        # uses for the same reason: APPROVED -> SUPERSEDED is the one
        # transition the immutability trigger still allows, and doing it
        # before the new row exists means there is never a moment with two
        # live versions of the same plan.
        self._plans.supersede_approved(approved.plan_id)
        version = PlanVersion(
            id=new_id(),
            plan_id=approved.plan_id,
            version=self._plans.next_version_number(approved.plan_id),
            spec=outcome.plans[0].model_dump(mode="json"),
            status="PROPOSED",
            created_by="planner_agent",
            created_at=now,
            rationale=outcome.rationale_for(0) or None,
        )
        self._plans.add_version(version)
        new_count = self._investigations.increment_revision_count(investigation_id)
        self._investigations.set_status(investigation_id, "AWAITING_APPROVAL")
        self._uow.commit()

        return GraphRevisionResult(
            version=version,
            revision_count=new_count,
            attempts=outcome.attempts,
            prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens,
        )

    def apply_human_revision(
        self, *, plan_version_id: UUID, requested_change: str, reason: str
    ) -> HumanRevisionResult | None:
        """The `revise_plan` job's body — the LLM call `request_revision`
        cannot make inside a request.

        No `User` argument and no ownership walk, matching every other
        method in this section: only a worker processing a job this service
        itself enqueued can reach this, and `request_revision` already did
        the authorization check before the job existed.

        Returns `None` when the target version is no longer `PROPOSED`. That
        is not an error — it is a redelivered job finding the work already
        done, the same idempotence shape `detect_leakage`'s handler relies on
        for its own at-least-once delivery.

        **Order matters.** The revision is generated and validated *before*
        anything is written. If `generate_revision` exhausts its
        reprompt-once-then-fail budget, this raises and nothing changes: v1
        stays `PROPOSED`, untouched, still reviewable. Superseding it first
        and only then discovering there is nothing valid to replace it with
        would leave the plan set one version short of a decision.
        """
        if self._planner is None:
            raise InvalidInputError("no planner is configured")

        version = self._plans.get_version(plan_version_id)
        if version is None:
            raise InvalidInputError("plan version not found")
        if version.status != "PROPOSED":
            return None

        previous_plan = parse_stored_spec(version.spec)
        if previous_plan.is_baseline:  # pragma: no cover - request_revision already refuses this
            raise InvalidInputError("the baseline plan cannot be revised")

        plan = self._plans.get_plan(version.plan_id)
        if plan is None:  # pragma: no cover - a version cannot outlive its plan
            raise InvalidInputError("plan not found")
        investigation = self.investigation_for_graph(plan.investigation_id)
        if investigation.human_revision_count >= MAX_HUMAN_REVISIONS:
            # A defence-in-depth re-check, not the primary control:
            # `request_revision` already checked this before enqueueing. This
            # catches the race where two revision requests on two different
            # PROPOSED plans of the same investigation were both accepted
            # before either had run — rare, but a `CHECK` violation on the
            # increment below would surface as an unclassified exception that
            # `classify_failure` retries forever rather than a clean refusal.
            raise InvalidInputError("this investigation has used its human revision budget")

        problem = _problem_from(investigation)
        profile = self.profile_for_graph(investigation.dataset_version_id)
        leakage = leakage_summary(self.findings_for_graph(investigation.dataset_version_id))

        change_note = f"{requested_change} (reason: {reason})" if reason else requested_change
        findings = [
            {
                "severity": "warning",
                "code": "USER_REQUESTED_CHANGE",
                "message": change_note,
            }
        ]

        try:
            outcome = self._planner.generate_revision(
                problem=problem,
                profile=profile,
                previous_plan=previous_plan,
                findings=findings,
                leakage=leakage,
                human_initiated=True,
            )
        except PlannerRejectedError as exc:
            raise InvalidInputError(
                "the planner could not produce a valid revision of this plan",
                details={"issues": [issue.code for issue in exc.issues]},
            ) from exc

        # Re-checked, not trusted from the read at the top of this method: a
        # `generate_revision` call is the slow part of this handler (an LLM
        # round trip with up to one reprompt), long enough for this worker's
        # lease to be reaped and the same job redelivered to, claimed by, and
        # *finished* by a second worker before this one gets back here. The
        # first check only proves the version was PROPOSED before the slow
        # call; without this second one, a stale worker would still compute a
        # fresh `next_version_number()` (avoiding the unique constraint) and
        # insert a second, superfluous PROPOSED version onto a plan another
        # worker had already revised — two live proposals of the same
        # lineage, which nothing downstream expects.
        current = self._plans.get_version(plan_version_id)
        if current is None or current.status != "PROPOSED":
            return None

        now = self._now()
        self._plans.supersede_version(plan_version_id)
        new_version = PlanVersion(
            id=new_id(),
            plan_id=version.plan_id,
            version=self._plans.next_version_number(version.plan_id),
            spec=outcome.plans[0].model_dump(mode="json"),
            status="PROPOSED",
            # 'user', not 'planner_agent': the LLM wrote the JSON, but the
            # plan would not exist without a human directing the change, and
            # `plan_versions_created_by_check` exists precisely to keep that
            # provenance claim distinguishable from an autonomous proposal.
            created_by="user",
            created_at=now,
            rationale=outcome.rationale_for(0) or None,
        )
        self._plans.add_version(new_version)
        new_count = self._investigations.increment_human_revision_count(investigation.id)
        self._uow.commit()
        return HumanRevisionResult(version=new_version, human_revision_count=new_count)

    def execution_for_plan_version(self, plan_version_id: UUID) -> Execution | None:
        return self._executions.get_by_idempotency_key(f"execute:{plan_version_id}")

    def approved_plan_version_for(self, investigation_id: UUID) -> PlanVersion | None:
        """The one APPROVED version across all of an investigation's plans.

        Returns at most one because `approve()` supersedes any previously
        approved version of the same plan before approving the new one — so
        "which plan was approved" always has a single answer, which is what
        the resume path needs and what an audit record has to be able to say.
        """
        for plan in self._plans.list_plans(investigation_id):
            for version in self._plans.list_versions(plan.id):
                if version.status == "APPROVED":
                    return version
        return None

    def set_investigation_status(self, investigation_id: UUID, status: str) -> None:
        """Move the *user-visible* lifecycle forward.

        Deliberately separate from the graph's own `current_node`. The graph
        may retry a node several times without the user's view of the
        investigation changing at all, and conflating the two would make a
        transient retry look like a state change to anyone watching.
        """
        self._investigations.set_status(investigation_id, status)
        self._uow.commit()

    def mark_execution_running(self, execution_id: UUID | None) -> None:
        """Record that the resumed graph reached execution.

        Tolerates `None` because week 7's graph can be driven in tests with no
        approval having happened. Week 9, which has real work to do here, will
        require it.
        """
        if execution_id is None:
            return
        self._executions.mark_running(execution_id, started_at=self._now())
        self._uow.commit()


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
