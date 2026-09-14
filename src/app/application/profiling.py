"""Profiling a stored dataset version.

**This was written in week 4 as the body of the week-8 job handler, and week 8
called it unchanged.** `hld.md` §4.2 specifies profiling as work a worker
picks off the queue — download the object, profile it, write the results —
and `app/worker/handlers.py` now does exactly that. Writing it four weeks
early was not unused scaffolding: it had real callers and real tests
throughout, and the shape it was written in was the shape the queue needed,
which is the cheap part to get right early and the expensive part to retrofit.

One thing week 8 *did* change, and it is the interesting part: losing a race
to another worker is now treated as success rather than as a failure. See
`profile_version`.

What is emphatically *not* here: an HTTP entry point that runs this inline.
`CLAUDE.md` §6 forbids expensive work inside a request, and a 100 MB pandas
parse is the definition of expensive. The API exposes reads only.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID

from app.domain.entities import DatasetFinding, DatasetProfile, Severity, User
from app.domain.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.domain.ids import new_id
from app.domain.repositories import (
    DatasetRepository,
    ObjectStore,
    ProfileRepository,
    ProjectRepository,
    UnitOfWork,
)
from app.domain.sandbox import ProfileRequest, SandboxPort, SandboxReport
from app.ml.profiling import Finding, ParseLimits, ProfileResult

# The value `ml/profiling.py` writes to `dataset_findings.detector`. Named here
# so the delete below is scoped to this family and cannot wipe the leakage
# findings a later run wrote against the same version.
STRUCTURAL_DETECTOR = "structural_profile"


@dataclass(frozen=True)
class ProfiledVersion:
    profile: DatasetProfile
    findings: list[DatasetFinding]
    # True when the profile already existed and nothing was recomputed. The
    # week-8 worker uses this to distinguish "I did the work" from "a
    # duplicate delivery arrived", which an at-least-once queue guarantees
    # will happen.
    was_cached: bool


class ProfilingService:
    def __init__(
        self,
        *,
        datasets: DatasetRepository,
        profiles: ProfileRepository,
        object_store: ObjectStore,
        uow: UnitOfWork,
        # Required, never optional, and never defaulted to an in-process
        # parse. This argument is what closes `threat-model.md` §90.1, and an
        # optional sandbox would mean a caller that forgot it silently
        # reopened the exact risk week 9 exists to end. Week 7 and week 8 each
        # shipped a bug from an optional dependency that switched off a rule;
        # this would have been the worst instance of that pattern here.
        sandbox: SandboxPort,
        limits: ParseLimits | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._datasets = datasets
        self._profiles = profiles
        self._object_store = object_store
        self._sandbox = sandbox
        self._uow = uow
        self._limits = limits or ParseLimits()
        self._now = clock or (lambda: datetime.now(UTC))

    def profile_version(self, *, dataset_version_id: UUID, force: bool = False) -> ProfiledVersion:
        """Profile one dataset version, idempotently.

        Idempotent in the strong sense, because the input is immutable: a
        dataset version's bytes can never change, so a profile computed twice
        is the same profile. The cheap path is the `get_profile` check below;
        the UNIQUE constraint on `dataset_version_id` is the arbiter when two
        workers race.

        **Losing that race is success, not failure**, and week 8 had to learn
        this the hard way. The check below runs *before* the parse, so two
        workers overlapping on one job both pass it — the second one only
        discovers the first at `commit()`, seconds or minutes later. Letting
        that `ConflictError` escape marked a job DEAD for work that had in
        fact completed perfectly, which put a row in `SELECT * FROM jobs WHERE
        status = 'DEAD'` that needed no action and looked like it did.

        This is the consumer half of ADR-004's "at-least-once delivery plus
        idempotent consumers", and `data-model.md` §3.7 already specified it:
        *never* check-then-insert, let the unique index be the arbiter, and
        **catch the violation**. We were doing the first two.
        """
        version = self._datasets.get_version(dataset_version_id)
        if version is None:
            raise NotFoundError("dataset version not found")

        if not force:
            existing = self._read_existing(dataset_version_id)
            if existing is not None:
                return existing

        result = self._compute(version.storage_uri)
        try:
            return self._persist(dataset_version_id, result)
        except ConflictError:
            # Another worker committed the same profile while this one was
            # parsing. Its rows are already in place and, because the bytes
            # are immutable, they are byte-for-byte the profile this worker
            # would have written. The session was rolled back by the unit of
            # work, so re-reading here is safe.
            self._uow.rollback()
            won_by_someone_else = self._read_existing(dataset_version_id)
            if won_by_someone_else is None:  # pragma: no cover - a different conflict
                # The constraint that fired was not the one we expect. Do not
                # swallow it: a ConflictError with no profile to show for it
                # is a real failure and belongs on the retry path.
                raise
            return won_by_someone_else

    def _read_existing(self, dataset_version_id: UUID) -> ProfiledVersion | None:
        profile = self._profiles.get_profile(dataset_version_id)
        if profile is None:
            return None
        return ProfiledVersion(
            profile=profile,
            findings=self._profiles.list_findings(dataset_version_id),
            was_cached=True,
        )

    def _compute(self, storage_uri: str) -> ProfileResult:
        """Download, then parse **inside the sandbox**.

        This is the line that closes `threat-model.md` §90.1. Week 4 shipped
        the caps in `ml/profiling.py` — the first half of §90's mitigation —
        and accepted the second half as a residual risk with an explicit
        closing condition: *deleted when week 9 moves `_compute` inside the
        sandbox.* Here it is.

        What changed is not the parsing. `profile_csv` is byte-for-byte the
        function week 4 wrote, and the caps still run before it. What changed
        is **where** it runs: a pandas bug reached by input that passes every
        cap now lands in a process with no network, no credentials, a read-only
        rootfs and a memory ceiling, instead of in the worker.

        The caps stay, as defence in depth, and the relationship between the
        two is worth stating: the caps produce a clean error message, and the
        container's memory limit converts a cap that was wrong into a killed
        container rather than a dead worker.
        """
        key = _object_key(storage_uri)
        with tempfile.TemporaryDirectory(prefix="profiling-") as scratch:
            local = Path(scratch) / "dataset.csv"
            self._object_store.download_to_file(key=key, destination=local)
            report = self._sandbox.run(
                ProfileRequest(
                    max_bytes=self._limits.max_bytes,
                    max_columns=self._limits.max_columns,
                    max_rows=self._limits.max_rows,
                    max_cell_bytes=self._limits.max_cell_bytes,
                ),
                dataset_path=local,
            )
        return _profile_result_from(report)

    def _persist(self, dataset_version_id: UUID, result: ProfileResult) -> ProfiledVersion:
        now = self._now()
        profile = DatasetProfile(
            id=new_id(),
            dataset_version_id=dataset_version_id,
            profile=result.profile,
            profiler_version=result.profiler_version,
            computed_at=now,
        )
        findings = [
            DatasetFinding(
                id=new_id(),
                dataset_version_id=dataset_version_id,
                code=finding.code,
                severity=finding.severity,
                column_name=finding.column_name,
                confidence=finding.confidence,
                detail=finding.detail,
                detector=finding.detector,
                detector_version=finding.detector_version,
                created_at=now,
            )
            for finding in result.findings
        ]

        # One transaction for all three writes. The reason is the same one
        # that put the dataset and its first version in a single transaction
        # in week 3, and the same one `hld.md` §4.2 gives for keeping the
        # queue in Postgres: a crash between "results written" and "job
        # marked done" must be impossible, and the only way to make it
        # impossible is for them to be the same commit.
        self._profiles.delete_findings(dataset_version_id, detector=STRUCTURAL_DETECTOR)
        self._profiles.add_profile(profile)
        self._profiles.add_findings(findings)
        self._datasets.set_version_shape(
            dataset_version_id,
            row_count=int(result.profile["row_count"]),
            column_count=int(result.profile["column_count"]),
        )
        self._uow.commit()

        return ProfiledVersion(profile=profile, findings=findings, was_cached=False)


class ProfileReadService:
    """Authorized reads of a profile and its findings.

    Separate from `ProfilingService` because the two have genuinely different
    concerns: this one enforces ownership and is called from an HTTP request,
    that one does heavy work and is called from a worker. Merging them would
    give the worker an authorization dependency it has no user for.
    """

    def __init__(
        self,
        *,
        datasets: DatasetRepository,
        projects: ProjectRepository,
        profiles: ProfileRepository,
    ) -> None:
        self._datasets = datasets
        self._projects = projects
        self._profiles = profiles

    def authorize(self, *, dataset_version_id: UUID, user: User) -> None:
        """Public so a caching route can check ownership before the cache.

        A cache hit must not be able to skip authorization, so the route
        needs to run this check on its own, ahead of the lookup. Exposing it
        is the honest way to allow that — the alternative, letting the route
        reach into a private method, hides a security-relevant call behind an
        underscore.
        """
        self._authorize(dataset_version_id, user)

    def get_profile(self, *, dataset_version_id: UUID, user: User) -> DatasetProfile:
        self._authorize(dataset_version_id, user)
        profile = self._profiles.get_profile(dataset_version_id)
        if profile is None:
            # 404, not 409 or 202: from the caller's side an unprofiled
            # version and a nonexistent one are the same absence of a
            # resource, and a distinct status would tell an unauthorized
            # prober that the version exists.
            raise NotFoundError("profile not found")
        return profile

    def list_findings(self, *, dataset_version_id: UUID, user: User) -> list[DatasetFinding]:
        self._authorize(dataset_version_id, user)
        return self._profiles.list_findings(dataset_version_id)

    def _authorize(self, dataset_version_id: UUID, user: User) -> None:
        """Resolve version -> dataset -> project -> owner.

        Three hops, every one of them collapsing to the same `NotFoundError`,
        for the reason week 2 established: a 403 confirms the row exists and
        turns an IDOR probe into an enumeration oracle. The check lives here
        rather than in the route so a route physically cannot read a profile
        without it having run.
        """
        version = self._datasets.get_version(dataset_version_id)
        if version is None:
            raise NotFoundError("dataset version not found")
        dataset = self._datasets.get(version.dataset_id)
        if dataset is None:
            raise NotFoundError("dataset version not found")
        project = self._projects.get(dataset.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("dataset version not found")


def _object_key(storage_uri: str) -> str:
    """`s3://bucket/some/key` -> `some/key`.

    Duplicated deliberately rather than imported from the S3 adapter:
    `application/` may not import `infrastructure/` (import-linter enforces
    it), and adding a port method for one line of string handling would be a
    worse trade than eight lines here.
    """
    without_scheme = storage_uri.removeprefix("s3://")
    _, _, key = without_scheme.partition("/")
    if not key:
        raise NotFoundError("dataset version has no object key")
    return key


def _profile_result_from(report: SandboxReport) -> ProfileResult:
    """Turn a sandbox report back into the domain result.

    The container's output is **untrusted input** even though we wrote the
    code inside it — ADR-005 says assume it is compromised, and Pydantic has
    already validated the shape by the time this runs. What is left here is
    translating a failure into an exception the caller's error policy already
    understands.

    The two failure kinds are kept apart deliberately. A runner that reported
    its own error knows the request was bad and says so with a code, and week
    8's `classify_failure` sends an `InvalidInputError` straight to DEAD. A
    container killed from outside — `oom_killed`, `timeout` — produced no
    result at all, and that is a resource condition worth retrying, so it is
    raised as `ServiceUnavailableError`.
    """
    if report.succeeded and report.result is not None and report.result.outcome is not None:
        outcome = report.result.outcome
        if outcome.kind != "profile":  # pragma: no cover - the request was a ProfileRequest
            raise InvalidInputError("the sandbox returned the wrong kind of result")
        return ProfileResult(
            profile=dict(outcome.profile),
            findings=[
                Finding(
                    code=finding.code,
                    severity=cast(Severity, finding.severity),
                    detector=finding.detector,
                    detector_version=finding.detector_version,
                    column_name=finding.column_name,
                    confidence=finding.confidence,
                    detail=dict(finding.detail),
                )
                for finding in outcome.findings
            ],
            profiler_version=outcome.profiler_version,
        )

    error = report.result.error if report.result is not None else None
    if error is not None:
        raise InvalidInputError(
            f"the dataset could not be profiled: {error.message}",
            details={"sandbox_error": error.code, "exit_reason": report.exit_reason},
        )
    raise ServiceUnavailableError(
        f"the profiling sandbox did not complete ({report.exit_reason})",
        details={"exit_reason": report.exit_reason, "exit_code": report.exit_code},
    )
