"""Profiling a stored dataset version.

**This function is the body of the week-8 job handler, written a month
early.** `hld.md` §4.2 specifies profiling as work a worker picks off the
queue — download the object, profile it, and write the results and the job
completion in one transaction. The queue does not exist yet, so today the
same function is driven by `scripts/profile_dataset_version.py` and by the
integration tests. In week 8 the worker calls it unchanged and adds the
`UPDATE jobs SET status='COMPLETED'` to the transaction that is already here.

That is deliberately not the same thing as building unused scaffolding. It
has real callers now, it is tested now, and the shape it is written in is the
shape the queue needs — which is the cheap part to get right early and the
expensive part to retrofit.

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
from uuid import UUID

from app.domain.entities import DatasetFinding, DatasetProfile, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.repositories import (
    DatasetRepository,
    ObjectStore,
    ProfileRepository,
    ProjectRepository,
    UnitOfWork,
)
from app.ml.profiling import ParseLimits, ProfileResult, profile_csv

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
        limits: ParseLimits | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._datasets = datasets
        self._profiles = profiles
        self._object_store = object_store
        self._uow = uow
        self._limits = limits or ParseLimits()
        self._now = clock or (lambda: datetime.now(UTC))

    def profile_version(self, *, dataset_version_id: UUID, force: bool = False) -> ProfiledVersion:
        """Profile one dataset version, idempotently.

        Idempotent in the strong sense, because the input is immutable: a
        dataset version's bytes can never change, so a profile computed twice
        is the same profile. The existing row is therefore returned as-is
        rather than recomputed, and the UNIQUE constraint on
        `dataset_version_id` is the backstop for two workers racing on the
        same job — the loser's commit fails rather than producing a second
        profile.
        """
        version = self._datasets.get_version(dataset_version_id)
        if version is None:
            raise NotFoundError("dataset version not found")

        if not force:
            existing = self._profiles.get_profile(dataset_version_id)
            if existing is not None:
                return ProfiledVersion(
                    profile=existing,
                    findings=self._profiles.list_findings(dataset_version_id),
                    was_cached=True,
                )

        result = self._compute(version.storage_uri)
        return self._persist(dataset_version_id, result)

    def _compute(self, storage_uri: str) -> ProfileResult:
        """Download and parse, with the bytes on disk rather than in memory.

        `TemporaryDirectory` rather than a long-lived scratch path: the file
        is removed on every exit including an exception, so a run of failed
        jobs cannot slowly fill the worker's disk. In week 9 this whole step
        moves inside the sandbox and the temp dir becomes the container's
        only writable mount.
        """
        key = _object_key(storage_uri)
        with tempfile.TemporaryDirectory(prefix="profiling-") as scratch:
            local = Path(scratch) / "dataset.csv"
            self._object_store.download_to_file(key=key, destination=local)
            return profile_csv(local, limits=self._limits)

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
