"""Running an approved plan, and its baseline, in the sandbox.

The use case behind `execute_plan` — the node the graph is interrupted
*before*, and therefore the first thing that happens after a human says yes.

**It runs two experiments, not one, and that is the interesting decision.**
`hld.md` §4.3 specifies `execute_plan` as "baseline first, then candidates,
each sandboxed", and CONTEXT.md §28 says every serious experiment needs a
baseline. But approval approves one *version*: a reviewer who picks the
gradient-boosting candidate has not separately clicked approve on the
majority-class baseline sitting next to it. Executing only what was clicked
would produce a candidate's ROC AUC with nothing to compare it against —
which is precisely the "0.94 sounds good" failure this product exists to
prevent.

So approving a candidate is treated as approving its comparison floor. That is
defensible rather than a shortcut, for three reasons worth being able to say
out loud: the behaviour is specified in the HLD; a registry baseline is
trivially safe by construction (it is `DummyClassifier`, it cannot overfit,
leak, or cost anything); and the baseline is drawn from the *same proposed
plan set the reviewer was looking at*, not invented here. What is never done
is running a second non-baseline model nobody approved.

**Everything expensive happens behind a port.** `SandboxPort` is a domain
interface; this module never imports Docker, never sees a flag, and cannot
weaken an isolation setting. The adapter (`sandbox/launcher.py`) owns those,
and the composition root puts the two together.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from app.application.audit import AuditTrail
from app.application.jobs import JobQueue
from app.domain.entities import (
    AuditAction,
    Execution,
    Experiment,
    ExperimentRun,
    Metric,
    PlanVersion,
    User,
)
from app.domain.errors import ConflictError, InvalidInputError, NotFoundError
from app.domain.ids import new_id
from app.domain.plan_spec import PlanSpec
from app.domain.repositories import (
    DatasetRepository,
    ExecutionRepository,
    ExperimentRepository,
    InvestigationRepository,
    ObjectStore,
    PlanRepository,
    ProjectRepository,
    UnitOfWork,
)
from app.domain.sandbox import SandboxPort, SandboxReport, TrainRequest

# Statuses `mark_cancel_requested` and `request_cancellation` refuse to act
# on: the execution has already reached its one final answer, and there is
# nothing left to stop.
_TERMINAL_EXECUTION_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


@dataclass(frozen=True)
class ExecutedExperiment:
    experiment: Experiment
    runs: list[ExperimentRun] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    #: `completed`, `oom_killed`, `timeout`, `nonzero_exit` — ADR-005's
    #: attributable-kill requirement, carried up to whoever asks.
    exit_reason: str = "completed"

    @property
    def succeeded(self) -> bool:
        return self.exit_reason == "completed"


@dataclass(frozen=True)
class ExecutionResult:
    execution: Execution
    experiments: list[ExecutedExperiment] = field(default_factory=list)
    #: True when nothing was run because a previous delivery of the same job
    #: had already done it. At-least-once delivery makes this a normal
    #: outcome, not an anomaly.
    was_replayed: bool = False

    @property
    def succeeded(self) -> bool:
        return bool(self.experiments) and all(e.succeeded for e in self.experiments)


class ExecutionService:
    def __init__(
        self,
        *,
        executions: ExecutionRepository,
        experiments: ExperimentRepository,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        datasets: DatasetRepository,
        object_store: ObjectStore,
        sandbox: SandboxPort,
        sandbox_image: str,
        uow: UnitOfWork,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._executions = executions
        self._experiments = experiments
        self._investigations = investigations
        self._plans = plans
        self._datasets = datasets
        self._object_store = object_store
        self._sandbox = sandbox
        # Recorded on every experiment. Half the reproducibility claim: the
        # spec and the dataset bytes are the other half, and without the image
        # the versions of pandas and scikit-learn that produced a number are
        # unrecoverable.
        self._sandbox_image = sandbox_image
        self._uow = uow
        self._now = clock or (lambda: datetime.now(UTC))

    # --- the use case ---------------------------------------------------------

    def execute(self, execution_id: UUID) -> ExecutionResult:
        """Run the approved plan and its baseline. Idempotent.

        Called from the graph's `execute_plan` node, which is reached by a
        `resume_investigation` job — and ADR-004 delivers jobs **at least
        once**. A redelivery after the container finished but before the
        transaction committed would otherwise retrain every model and store a
        second set of metrics differing only by noise.

        Idempotency is by lookup *and* by constraint: the check below skips the
        expensive work, and `experiments (execution_id, plan_version_id)` is
        unique so two concurrent deliveries cannot both insert. Never one
        without the other — a check alone is a TOCTOU race.
        """
        execution = self._executions.get(execution_id)
        if execution is None:
            raise NotFoundError("execution not found")

        approved = self._plans.get_version(execution.plan_version_id)
        if approved is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("the approved plan version no longer exists")

        already = self._experiments.get_by_execution_and_plan(execution_id, approved.id)
        if already is not None:
            return ExecutionResult(execution=execution, was_replayed=True)

        # The service owns the whole lifecycle, not just the end of it. The
        # first version relied on the graph node having called
        # `mark_execution_running` first, and `executions_timing_check` —
        # "finished_at IS NULL OR started_at IS NOT NULL", written in week 7 —
        # rejected the closing UPDATE the moment anything else called this.
        # The constraint was right and the code was wrong: a use case that
        # only works when its caller remembers a prerequisite is a use case
        # with a hidden precondition. `started_at` uses coalesce, so a
        # redelivery does not move it.
        self._executions.mark_running(execution_id, started_at=self._now())

        dataset_path_source = self._dataset_key(execution)
        plans = self._plans_to_run(execution, approved)

        executed: list[ExecutedExperiment] = []
        # One temp directory for the whole execution: the dataset is
        # downloaded once and handed to each container in turn, rather than
        # pulled from object storage per experiment. The adapter copies it
        # into each container's own staging directory, so the runs still
        # cannot see each other's inputs.
        with tempfile.TemporaryDirectory(prefix="execution-") as scratch:
            local = Path(scratch) / "dataset.csv"
            self._object_store.download_to_file(key=dataset_path_source, destination=local)

            for version, spec, kind in plans:
                executed.append(self._run_one(execution, version, spec, kind, local))

        # One transaction for every experiment, every run, every metric and the
        # execution's own status. A partial commit would leave an execution
        # marked COMPLETED with a baseline and no candidate, which reads as a
        # finished comparison against a missing number.
        self._executions.mark_finished(
            execution_id,
            status="COMPLETED" if all(e.succeeded for e in executed) else "FAILED",
            finished_at=self._now(),
            error_code=None if all(e.succeeded for e in executed) else "experiment_failed",
        )
        self._uow.commit()

        refreshed = self._executions.get(execution_id) or execution
        return ExecutionResult(execution=refreshed, experiments=executed)

    # --- internals ------------------------------------------------------------

    def _plans_to_run(
        self, execution: Execution, approved: PlanVersion
    ) -> list[tuple[PlanVersion, PlanSpec, str]]:
        """The approved plan, plus its baseline if the approved one is not one.

        The baseline is looked up among the *same investigation's* proposed
        plans rather than constructed here, so the model that runs is one the
        planner proposed and the reviewer saw. `is_baseline` on the stored spec
        is the discriminator, and `PlanSpec` already refuses a document whose
        `is_baseline` disagrees with the registry — so this cannot be talked
        into running a gradient-boosting model as "the baseline".
        """
        approved_spec = PlanSpec.model_validate(approved.spec)
        ordered: list[tuple[PlanVersion, PlanSpec, str]] = []

        if not approved_spec.is_baseline:
            baseline = self._find_baseline(execution.investigation_id, exclude=approved.id)
            if baseline is not None:
                # Baseline first, as `hld.md` §4.3 specifies. It is the cheap
                # one, so a resource failure on the expensive candidate still
                # leaves a floor recorded rather than nothing at all.
                ordered.append((baseline[0], baseline[1], "BASELINE"))

        ordered.append(
            (approved, approved_spec, "BASELINE" if approved_spec.is_baseline else "CANDIDATE")
        )
        return ordered

    def _find_baseline(
        self, investigation_id: UUID, *, exclude: UUID
    ) -> tuple[PlanVersion, PlanSpec] | None:
        for plan in self._plans.list_plans(investigation_id):
            for version in self._plans.list_versions(plan.id):
                if version.id == exclude or version.status == "REJECTED":
                    continue
                try:
                    spec = PlanSpec.model_validate(version.spec)
                except ValueError:  # pragma: no cover - stored specs were validated
                    continue
                if spec.is_baseline:
                    return version, spec
        return None

    def _dataset_key(self, execution: Execution) -> str:
        investigation = self._investigations.get(execution.investigation_id)
        if investigation is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("investigation not found")
        version = self._datasets.get_version(investigation.dataset_version_id)
        if version is None:  # pragma: no cover - guarded by the FK
            raise InvalidInputError("the dataset version this investigation used is gone")
        return _object_key(version.storage_uri)

    def _run_one(
        self,
        execution: Execution,
        version: PlanVersion,
        spec: PlanSpec,
        kind: str,
        dataset_path: Path,
    ) -> ExecutedExperiment:
        started = self._now()
        report = self._sandbox.run(TrainRequest(plan=spec), dataset_path=dataset_path)
        finished = self._now()

        experiment = Experiment(
            id=new_id(),
            execution_id=execution.id,
            plan_version_id=version.id,
            kind="BASELINE" if kind == "BASELINE" else "CANDIDATE",
            model_key=str(spec.model.model_key),
            hyperparams=dict(spec.model.hyperparameters),
            validation_spec=spec.validation.model_dump(mode="json"),
            executor_version=_executor_version(report),
            sandbox_image=self._sandbox_image,
            created_at=started,
        )
        self._experiments.add_experiment(experiment)

        if not report.succeeded:
            # A failed experiment is still a recorded experiment. Deleting the
            # row and reporting only an error would lose the one thing the user
            # needs: which plan failed, how, and how long it ran before it did.
            run = ExperimentRun(
                id=new_id(),
                experiment_id=experiment.id,
                fold_index=None,
                status="FAILED",
                resource_usage=_resource_usage(report),
                started_at=started,
                finished_at=finished,
            )
            self._experiments.add_run(run)
            return ExecutedExperiment(
                experiment=experiment, runs=[run], exit_reason=report.exit_reason
            )

        assert report.result is not None and report.result.outcome is not None
        outcome = report.result.outcome
        if outcome.kind != "train":  # pragma: no cover - the request was a TrainRequest
            raise InvalidInputError("the sandbox returned the wrong kind of result")

        runs: list[ExperimentRun] = []
        metrics: list[Metric] = []
        for fold in outcome.folds:
            run = ExperimentRun(
                id=new_id(),
                experiment_id=experiment.id,
                fold_index=fold.fold_index,
                status="COMPLETED",
                resource_usage={
                    **_resource_usage(report),
                    "train_rows": fold.train_rows,
                    "test_rows": fold.test_rows,
                },
                started_at=started,
                finished_at=finished,
            )
            self._experiments.add_run(run)
            runs.append(run)
            # One row per metric per fold. The variance across these rows is
            # what week 11's Skeptic needs; an average computed here would
            # destroy it before it was ever stored.
            fold_metrics = [
                Metric(id=new_id(), experiment_run_id=run.id, name=name, value=float(value))
                for name, value in sorted(fold.metrics.items())
            ]
            self._experiments.add_metrics(fold_metrics)
            metrics.extend(fold_metrics)

        return ExecutedExperiment(experiment=experiment, runs=runs, metrics=metrics)


def _executor_version(report: SandboxReport) -> str:
    result = report.result
    if result is not None and result.outcome is not None and result.outcome.kind == "train":
        return result.outcome.executor_version
    # The container never got far enough to say. Recorded honestly rather than
    # defaulted to the version this process happens to be running, which would
    # be a claim about an image we did not observe.
    return "unknown"


def _resource_usage(report: SandboxReport) -> dict[str, object]:
    """What ADR-005 requires be recorded about how a run ended.

    `error_code` and `error_message` come from the runner when it reported a
    failure itself; they are absent when the container was killed from
    outside, and that absence is informative — it is how "the plan was wrong"
    is told apart from "the kernel stopped us".
    """
    usage: dict[str, object] = {
        "exit_reason": report.exit_reason,
        "exit_code": report.exit_code,
        "duration_seconds": round(report.duration_seconds, 3),
    }
    error = report.result.error if report.result is not None else None
    if error is not None:
        usage["error_code"] = error.code
        usage["error_message"] = error.message
    return usage


class ExecutionReadService:
    """`GET /executions/{id}` and `POST /executions/{id}/cancel`.

    Deliberately **not** a second entry point into `ExecutionService`, which
    owns `.execute()` — real sandbox work, minutes of CPU, exactly what
    CLAUDE.md §6 forbids inside a request. Wiring a route to this class
    instead is the same structural trick `get_plan_service` uses for the
    planner: no route can reach `.execute()` by construction, because no
    route is ever handed an object that has one.
    """

    def __init__(
        self,
        *,
        executions: ExecutionRepository,
        projects: ProjectRepository,
        jobs: JobQueue,
        audit: AuditTrail,
        uow: UnitOfWork,
    ) -> None:
        self._executions = executions
        self._projects = projects
        self._jobs = jobs
        self._audit = audit
        self._uow = uow

    def get_owned_execution(self, *, execution_id: UUID, user: User) -> Execution:
        return self._owned_execution(execution_id, user)

    def request_cancellation(self, *, execution_id: UUID, user: User) -> Execution:
        """Ask the job behind this execution to stop, and say so on the row.

        **What this does and does not guarantee.** The job's own
        `CANCEL_REQUESTED` flag is checked cooperatively, once, at the top of
        the next handler attempt (`worker/handlers.py`) — there is no
        per-node check inside the graph and no mid-run check inside a
        training container. A `QUEUED` job that has not started, or a
        `RUNNING` job between attempts after a retry, stops. A container
        already training runs to completion or its own timeout; this call
        does not reach into it. Week 8 recorded that as a deliberate gap
        until "the sandbox makes a hard kill safe" — it still has not, so
        this endpoint does not claim otherwise.

        The execution's own `status` is set to `CANCEL_REQUESTED` for a
        client's benefit only. Nothing reads it back to change behaviour —
        the job's flag is what the worker actually checks — so a caller who
        only has this execution id, and no reason to know a job exists
        behind it, still sees that a cancellation was requested.
        """
        execution = self._owned_execution(execution_id, user, audit_action="execution.cancel")
        if execution.status in _TERMINAL_EXECUTION_STATUSES:
            raise ConflictError(
                f"execution has already reached a final status ({execution.status})"
            )

        self._executions.mark_cancel_requested(execution.id)
        # Keyed on the plan version, matching `resume_investigation_job`'s own
        # idempotency key exactly — one approved version, one execution, one
        # resume job. No job found means the resume was never enqueued (or
        # this execution predates the job queue in a test fixture); the
        # execution-row update above is still real and still returned.
        job = self._jobs.get_by_idempotency_key(f"resume:{execution.plan_version_id}")
        if job is not None:
            self._jobs.request_cancellation(job.id)

        self._audit.record(
            "execution.cancel",
            resource_type="execution",
            actor_user_id=user.id,
            resource_id=execution.id,
        )
        self._uow.commit()

        updated = self._executions.get(execution.id)
        assert updated is not None  # just written, in this same request
        return updated

    def _owned_execution(
        self, execution_id: UUID, user: User, *, audit_action: AuditAction | None = None
    ) -> Execution:
        """`execution.project_id` is denormalised for exactly this: one
        indexed read to the owner, instead of the four-hop walk a plan
        version needs (`data-model.md` §3.4).

        `audit_action` is set only by state-changing callers — the plain GET
        does not audit a denial, matching every other read in this codebase
        (`DatasetService._owned_dataset`).
        """
        execution = self._executions.get(execution_id)
        project = self._projects.get(execution.project_id) if execution is not None else None
        if execution is None or project is None or project.owner_id != user.id:
            if audit_action is not None:
                self._audit.deny(
                    audit_action,
                    resource_type="execution",
                    actor_user_id=user.id,
                    resource_id=execution_id,
                    details={"reason": "not_found" if execution is None else "foreign"},
                )
            raise NotFoundError("execution not found")
        return execution


def _object_key(storage_uri: str) -> str:
    """`s3://bucket/some/key` -> `some/key`.

    The same three lines as in `application/profiling.py`, and duplicated for
    the same reason recorded there: `application/` may not import
    `infrastructure/`, and adding a port method for one line of string
    handling would be a worse trade than the duplication.
    """
    without_scheme = storage_uri.split("://", 1)[-1]
    return without_scheme.split("/", 1)[1] if "/" in without_scheme else without_scheme
