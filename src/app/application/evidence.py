"""Collecting evidence from a finished execution.

The use case behind the `collect_evidence` node — `hld.md` §4.3 lists it as
**deterministic**, "metrics → evidence rows + provenance", and that is
exactly all it does. No model is called here and none can be: this service
takes no `LLMPort`, so there is no injection point for one.

What it produces, in one transaction:

- one **MODEL_PERFORMANCE** row per experiment that measured anything,
- one **MODEL_COMPARISON** row per candidate, against the execution's
  baseline,
- one **LEAKAGE_SIGNAL** row per warning-or-critical finding on the dataset
  version the investigation used,
- one **DATASET_PROFILE** summary row,
- one **claim** per candidate, quoting the planner's own rationale, linked to
  its comparison by a relation *computed from the numbers*.

That last line is the week's idea, and it is worth saying out loud in an
interview: **the claim is prose and the edge is arithmetic.** The LLM wrote
"gradient boosting should beat the majority-class floor"; whether the row
linking that sentence to the measurement says SUPPORTS or CONTRADICTS is
decided by the sign of a subtraction and the registry's `greater_is_better`.
A model that oversold itself gets a CONTRADICTS edge against its own
sentence, written by code it cannot reach.

**Idempotency, because the job is at-least-once.** `collect_evidence` runs in
the same graph run as `execute_plan`, so a worker that dies between the
evidence write and the checkpoint write gets the node replayed. Every row
carries a `derivation_key` naming what it was derived *from*, the collection
skips keys already present, and `evidence_derivation_key_uq` makes a
concurrent second delivery fail rather than duplicate. Never the check without
the constraint — the same pairing week 8's queue and week 9's executor use,
for the same reason.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from app.domain.entities import (
    Claim,
    ClaimEvidence,
    DatasetFinding,
    Evidence,
    Experiment,
    Investigation,
    PlanVersion,
    User,
)
from app.domain.errors import NotFoundError
from app.domain.evidence import (
    ComparisonOutcome,
    DerivedEvidence,
    ExperimentMetrics,
    FoldMetrics,
    comparison_evidence,
    leakage_evidence,
    performance_evidence,
    profile_evidence,
)
from app.domain.ids import new_id
from app.domain.plan_spec import PlanSpec
from app.domain.repositories import (
    EvidenceRepository,
    ExecutionRepository,
    ExperimentRepository,
    InvestigationRepository,
    PlanRepository,
    ProfileRepository,
    ProjectRepository,
    UnitOfWork,
)

#: Severities that become citable evidence. `info` findings are descriptive —
#: "this column is 12% null" — and promoting every one of them would bury the
#: two findings a reviewer must actually read under forty they must not.
#: The findings themselves all remain in `dataset_findings`; this filter
#: decides what gets *cited*, not what gets kept.
EVIDENTIAL_SEVERITIES = frozenset({"warning", "critical"})


@dataclass(frozen=True)
class EvidenceCollection:
    evidence: list[Evidence] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    links: list[ClaimEvidence] = field(default_factory=list)
    #: True when this execution had already been collected. At-least-once
    #: delivery makes this a normal outcome, not an anomaly — the same
    #: vocabulary `ExecutionResult.was_replayed` uses.
    was_replayed: bool = False


class EvidenceService:
    def __init__(
        self,
        *,
        evidence: EvidenceRepository,
        executions: ExecutionRepository,
        experiments: ExperimentRepository,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        profiles: ProfileRepository,
        projects: ProjectRepository,
        uow: UnitOfWork,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._evidence = evidence
        self._executions = executions
        self._experiments = experiments
        self._investigations = investigations
        self._plans = plans
        self._profiles = profiles
        self._projects = projects
        self._uow = uow
        self._now = clock or (lambda: datetime.now(UTC))

    # --- the use case ---------------------------------------------------------

    def collect(self, execution_id: UUID) -> EvidenceCollection:
        """Derive every piece of evidence this execution supports. Idempotent.

        **Idempotency is by derivation key, not by execution**, and that
        distinction was a bug before it was a design. Checking "has this
        execution been collected?" fails twice over: an execution whose every
        container died writes no execution-scoped evidence, so the check would
        find nothing and re-derive the dataset-level rows into a unique
        violation; and week 11's revise-and-rerun gives one investigation a
        *second* execution, which would re-derive the same LEAKAGE_SIGNAL rows
        — same findings, same keys — and fail the same way.

        Keying on what each row is derived *from* handles both: a replay
        derives the same keys and writes nothing, a second execution derives
        new performance and comparison keys and writes only those, and the
        dataset-level rows are written once per investigation because that is
        the scope on which they are true.
        """
        execution = self._executions.get(execution_id)
        if execution is None:
            raise NotFoundError("execution not found")

        investigation = self._investigations.get(execution.investigation_id)
        if investigation is None:  # pragma: no cover - guarded by the FK
            raise NotFoundError("investigation not found")

        existing_evidence = {
            row.derivation_key for row in self._evidence.list_for_investigation(investigation.id)
        }
        existing_claims = {
            claim.derivation_key
            for claim in self._evidence.list_claims(investigation.id)
            if claim.derivation_key is not None
        }

        measured = self._measurements(execution_id)
        derived: list[DerivedEvidence] = []
        comparisons: dict[UUID, ComparisonOutcome] = {}

        for item in measured:
            performance = performance_evidence(item)
            if performance is not None:
                derived.append(performance)

        baseline = next((item for item in measured if item.kind == "BASELINE"), None)
        if baseline is not None:
            for item in measured:
                if item.kind != "CANDIDATE":
                    continue
                outcome = comparison_evidence(candidate=item, baseline=baseline)
                if outcome is None:
                    continue
                comparisons[item.experiment_id] = outcome
                derived.append(outcome.evidence)

        derived.extend(self._dataset_evidence(investigation))

        now = self._now()
        rows = [
            self._row(derivation, investigation=investigation, execution_id=execution_id, now=now)
            for derivation in derived
            if derivation.derivation_key not in existing_evidence
        ]
        by_key = {row.derivation_key: row for row in rows}

        claims, links = self._claims_for(
            measured=measured,
            comparisons=comparisons,
            evidence_by_key=by_key,
            existing_claims=existing_claims,
            investigation=investigation,
            now=now,
        )

        if not rows and not claims:
            return EvidenceCollection(was_replayed=True)

        self._evidence.add_evidence(rows)
        self._evidence.add_claims(claims)
        self._evidence.link(links)
        # One commit for the rows, the claims and the edges together. A
        # partial commit would leave a claim pointing at evidence that was
        # never written — and the skip-if-the-key-exists logic above relies on
        # exactly this: because a claim and its edge are written in the same
        # transaction, a claim whose key is already present is a claim whose
        # edge is already present too, so skipping the pair is safe.
        self._uow.commit()
        return EvidenceCollection(evidence=rows, claims=claims, links=links)

    # --- reads ----------------------------------------------------------------

    def list_evidence(self, *, investigation_id: UUID, user: User) -> list[Evidence]:
        self._authorized_investigation(investigation_id, user)
        return self._evidence.list_for_investigation(investigation_id)

    def list_claims(
        self, *, investigation_id: UUID, user: User
    ) -> tuple[list[Claim], list[ClaimEvidence]]:
        """A claim list and its edges, in two queries rather than one per claim."""
        self._authorized_investigation(investigation_id, user)
        return (
            self._evidence.list_claims(investigation_id),
            self._evidence.list_links(investigation_id),
        )

    def _authorized_investigation(self, investigation_id: UUID, user: User) -> Investigation:
        """Ownership, collapsing every miss to the same `NotFoundError`.

        The same shape as `PlanService._authorized_version_and_plan`, and the
        same reason: a 403 on someone else's investigation confirms that it
        exists, which is an enumeration oracle. Not found and not yours are
        indistinguishable from outside.
        """
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("investigation not found")
        return investigation

    # --- internals ------------------------------------------------------------

    def _measurements(self, execution_id: UUID) -> list[ExperimentMetrics]:
        """Assemble every experiment's folds into the derivation's input shape.

        This is the layer's N+1, and it is here knowingly rather than by
        accident: experiments per execution are at most two (a candidate and
        its baseline) and folds are capped at `n_splits <= 20` by `PlanSpec`,
        so the worst case is a bounded ~40 small indexed reads on the worker,
        off the request path. It has not been profiled, and the honest thing
        to say is that it has not needed to be. If a future execution fans out
        to many candidates this becomes one join, not a bigger loop.
        """
        measurements: list[ExperimentMetrics] = []
        for experiment in self._experiments.list_experiments(execution_id):
            spec = self._spec_for(experiment)
            if spec is None:  # pragma: no cover - guarded by the FK
                continue
            folds: list[FoldMetrics] = []
            for run in self._experiments.list_runs(experiment.id):
                metrics = self._experiments.list_metrics(run.id)
                if not metrics:
                    # A failed fold: a recorded run with nothing measured.
                    # Dropped rather than carried as an empty mapping, so the
                    # derivation's fold counts mean "folds that produced a
                    # number" and not "folds that were attempted".
                    continue
                folds.append(
                    FoldMetrics(
                        fold_index=run.fold_index,
                        metrics={metric.name: metric.value for metric in metrics},
                    )
                )
            measurements.append(
                ExperimentMetrics(
                    experiment_id=experiment.id,
                    plan_version_id=experiment.plan_version_id,
                    kind=experiment.kind,
                    model_key=experiment.model_key,
                    primary_metric=spec.primary_metric,
                    executor_version=experiment.executor_version,
                    sandbox_image=experiment.sandbox_image,
                    validation_spec=experiment.validation_spec,
                    folds=folds,
                )
            )
        return measurements

    def _dataset_evidence(self, investigation: Investigation) -> list[DerivedEvidence]:
        """Leakage signals and the profile summary for the dataset version used.

        Read from the investigation's own `dataset_version_id` rather than
        from anything in the plan: the version is immutable and content-
        addressed (week 3), so evidence derived from it stays true forever,
        which is the property that makes a citation worth storing.
        """
        version_id = investigation.dataset_version_id
        derived: list[DerivedEvidence] = [
            leakage_evidence(finding)
            for finding in self._profiles.list_findings(version_id)
            if finding.severity in EVIDENTIAL_SEVERITIES
        ]

        profile = self._profiles.get_profile(version_id)
        if profile is not None:
            target = (investigation.problem_spec or {}).get("target")
            derived.append(
                profile_evidence(
                    profile=profile.profile,
                    profiler_version=profile.profiler_version,
                    target=None if target is None else str(target),
                )
            )
        return derived

    def _claims_for(
        self,
        *,
        measured: list[ExperimentMetrics],
        comparisons: dict[UUID, ComparisonOutcome],
        evidence_by_key: dict[str, Evidence],
        existing_claims: set[str],
        investigation: Investigation,
        now: datetime,
    ) -> tuple[list[Claim], list[ClaimEvidence]]:
        """One claim per candidate, quoting the planner, linked by the numbers.

        The text is taken **verbatim** from `plan_versions.rationale` — prose
        a model wrote, that plan validation accepted and that a human saw
        before approving. It is not re-generated, summarised or rephrased
        here: a claim whose wording drifted from what the reviewer approved
        would be a different claim wearing an approval it never got.

        A plan with no rationale produces no claim. Writing "this model is
        better" on the planner's behalf would be this service asserting
        something and then supplying its own evidence for it, which is why
        `ClaimAuthor` has no `evidence_agent` member.
        """
        claims: list[Claim] = []
        links: list[ClaimEvidence] = []

        for item in measured:
            outcome = comparisons.get(item.experiment_id)
            if outcome is None:
                continue
            derivation_key = f"PLAN_RATIONALE:{item.plan_version_id}"
            if derivation_key in existing_claims:
                continue
            version = self._plans.get_version(item.plan_version_id)
            rationale = (version.rationale or "").strip() if version else ""
            if not rationale:
                continue

            claim = Claim(
                id=new_id(),
                investigation_id=investigation.id,
                project_id=investigation.project_id,
                text=rationale,
                # PROPOSED, always. Week 11's deterministic policy is the only
                # thing that may move this column, and `confidence` stays NULL
                # until that policy computes one.
                status="PROPOSED",
                created_by="planner_agent",
                created_at=now,
                derivation_key=derivation_key,
            )
            claims.append(claim)

            evidence = evidence_by_key.get(outcome.evidence.derivation_key)
            if evidence is not None:
                links.append(
                    ClaimEvidence(
                        claim_id=claim.id,
                        evidence_id=evidence.id,
                        relation=outcome.relation,
                        # `weight` stays NULL. It is how *strongly* the
                        # evidence bears on the claim, and that is a judgement
                        # from the fold spread — week 11's, not this
                        # function's. A number here would be one nobody
                        # computed.
                        weight=None,
                    )
                )
        return claims, links

    def _spec_for(self, experiment: Experiment) -> PlanSpec | None:
        version: PlanVersion | None = self._plans.get_version(experiment.plan_version_id)
        if version is None:  # pragma: no cover - guarded by the FK
            return None
        try:
            return PlanSpec.model_validate(version.spec)
        except ValueError:  # pragma: no cover - stored specs were validated on write
            return None

    def _row(
        self,
        derivation: DerivedEvidence,
        *,
        investigation: Investigation,
        execution_id: UUID,
        now: datetime,
    ) -> Evidence:
        """Attach identity and provenance to a pure derivation.

        The three provenance ids are set by *kind* rather than uniformly: a
        leakage signal has a dataset version and no execution, because it was
        true before this execution ran and stays true after it. Stamping the
        execution onto it would make the row look like a product of a training
        run it has nothing to do with — and would make the idempotency check
        ("has this execution been collected?") return rows that a *different*
        execution wrote.
        """
        scoped_to_execution = derivation.kind in {"MODEL_PERFORMANCE", "MODEL_COMPARISON"}
        return Evidence(
            id=new_id(),
            investigation_id=investigation.id,
            project_id=investigation.project_id,
            kind=derivation.kind,
            payload=derivation.payload,
            derivation_key=derivation.derivation_key,
            tool=derivation.tool,
            tool_version=derivation.tool_version,
            parameters=derivation.parameters,
            created_at=now,
            dataset_version_id=investigation.dataset_version_id,
            execution_id=execution_id if scoped_to_execution else None,
            experiment_id=derivation.experiment_id,
        )


def findings_worth_citing(findings: list[DatasetFinding]) -> list[DatasetFinding]:
    """The filter, exposed so a test can assert on it rather than infer it."""
    return [finding for finding in findings if finding.severity in EVIDENTIAL_SEVERITIES]
