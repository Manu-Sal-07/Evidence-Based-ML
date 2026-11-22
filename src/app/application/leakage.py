"""Running the leakage detectors over a stored dataset version.

Same shape as `application/profiling.py`, and for the same reason: this is the
body of a week-8 job handler, written early, driven today by a script and the
integration tests. Download, detect, write in one transaction.

One difference from profiling, and it is the whole reason `hld.md` §124 keeps
the two apart: profiling runs on upload and needs nothing but the bytes, while
this needs a `ProblemSpec` and therefore cannot run until someone has said
what they are trying to predict. In week 7 that spec arrives from the
`understand_problem` graph node; today it is supplied by the caller.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID

from app.domain.entities import DatasetFinding
from app.domain.errors import InvalidInputError, NotFoundError, ServiceUnavailableError
from app.domain.ids import new_id
from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.domain.repositories import (
    DatasetRepository,
    ObjectStore,
    ProfileRepository,
    UnitOfWork,
)
from app.domain.sandbox import LeakageRequest, SandboxPort, SandboxReport
from app.ml.leakage import DETECTOR_VERSION
from app.ml.profiling import Finding, ParseLimits, Severity

# The value written to `dataset_findings.detector` by everything in this
# module. Findings are replaced per detector family, so a leakage re-run must
# not delete the structural findings profiling wrote — see
# `ProfileRepository.delete_findings`.
LEAKAGE_DETECTOR = "leakage"


@dataclass(frozen=True)
class LeakageResult:
    spec: ProblemSpec
    findings: list[DatasetFinding]


class LeakageService:
    def __init__(
        self,
        *,
        datasets: DatasetRepository,
        profiles: ProfileRepository,
        object_store: ObjectStore,
        uow: UnitOfWork,
        # Required, exactly as `ProfilingService` takes it, and for the same
        # reason stated there: an optional sandbox would mean a caller that
        # forgot it silently parses untrusted CSV in the worker process.
        # Week 12.5 made that failure reachable for the first time by wiring
        # these detectors into the live path, so the argument stops being
        # theoretical here.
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

    def detect(
        self,
        *,
        dataset_version_id: UUID,
        task_type: str,
        target: str,
        time_column: str | None = None,
    ) -> LeakageResult:
        """Validate the spec, run the detectors, persist the findings.

        **The profile must already exist.** Not a convenience — the detectors
        read `identifier_rate` and `semantic_type` from it, and the spec is
        validated against it, so running leakage detection on an unprofiled
        version would mean re-deriving week 4's conclusions here and letting
        the two drift. `hld.md` §4.2's ordering, enforced rather than assumed.
        """
        version = self._datasets.get_version(dataset_version_id)
        if version is None:
            raise NotFoundError("dataset version not found")

        stored_profile = self._profiles.get_profile(dataset_version_id)
        if stored_profile is None:
            raise InvalidInputError(
                "dataset version has not been profiled yet; leakage detection needs a profile"
            )

        # Validated *before* the file is downloaded. A bad target is a caller
        # error that costs nothing to detect, and paying for a 100 MB
        # download first would be spending real money to reach the same "no".
        spec = validate_against_profile(
            task_type=task_type,
            target=target,
            time_column=time_column,
            profile=stored_profile.profile,
        )

        raw_findings = self._detect_in_sandbox(
            storage_uri=version.storage_uri, spec=spec, profile=stored_profile.profile
        )

        now = self._now()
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
            for finding in raw_findings
        ]

        # Scoped to this detector family. Deleting every finding for the
        # version would wipe the structural findings profiling wrote, which
        # would make "run leakage detection" silently destroy week 4's output
        # — a data-loss bug that no test of the leakage findings themselves
        # would ever catch.
        self._profiles.delete_findings(dataset_version_id, detector=LEAKAGE_DETECTOR)
        self._profiles.add_findings(findings)
        self._uow.commit()

        return LeakageResult(spec=spec, findings=findings)

    def _detect_in_sandbox(
        self, *, storage_uri: str, spec: ProblemSpec, profile: dict[str, object]
    ) -> list[Finding]:
        """Download, then detect **inside the sandbox**.

        This method used to be `_load`, and it called `pd.read_csv` directly
        in the worker process. That was invisible for three weeks because
        nothing in `src/` called `detect()` at all — the detectors ran only
        from tests and scripts. Week 12.5 wired them into the live path, and
        wiring them without moving this would have put untrusted CSV parsing
        back into the worker and quietly falsified `threat-model.md` §90's
        claim that "the parse itself runs inside the sandbox", which week 9
        earned by moving `ProfilingService._compute` in.

        The detectors are unchanged. What changed is where they run: a pandas
        defect reached by a CSV that passes every cap now lands in a process
        with no network, no credentials, a read-only rootfs and a memory
        ceiling, instead of in the worker that holds the database pool.
        """
        key = _object_key(storage_uri)
        with tempfile.TemporaryDirectory(prefix="leakage-") as scratch:
            local = Path(scratch) / "dataset.csv"
            self._object_store.download_to_file(key=key, destination=local)
            report = self._sandbox.run(
                LeakageRequest(
                    task_type=spec.task_type,
                    target=spec.target,
                    time_column=spec.time_column,
                    profile=profile,
                    max_bytes=self._limits.max_bytes,
                    max_columns=self._limits.max_columns,
                    max_rows=self._limits.max_rows,
                    max_cell_bytes=self._limits.max_cell_bytes,
                ),
                dataset_path=local,
            )
        return _findings_from(report)


def _findings_from(report: SandboxReport) -> list[Finding]:
    """Turn a sandbox report back into domain findings.

    Mirrors `profiling._profile_result_from`, including the split between the
    two failure kinds, because week 8's `classify_failure` reads exactly that
    distinction: a runner that reported its own error knows the request was
    bad and will be bad again, so it becomes `InvalidInputError` and the job
    goes DEAD; a container killed from outside produced no result and is a
    resource condition worth retrying, so it becomes
    `ServiceUnavailableError`.

    **"No leakage found" and "detection failed" must never collapse into each
    other.** An empty finding list is a real, useful answer; a failure that
    returned an empty list would be a plan approved against a check that never
    ran, which is the worst outcome this module can produce.
    """
    if report.succeeded and report.result is not None and report.result.outcome is not None:
        outcome = report.result.outcome
        if outcome.kind != "leakage":  # pragma: no cover - the request was a LeakageRequest
            raise InvalidInputError("the sandbox returned the wrong kind of result")
        return [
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
        ]

    error = report.result.error if report.result is not None else None
    if error is not None:
        raise InvalidInputError(
            f"leakage detection failed: {error.message}",
            details={"sandbox_error": error.code, "exit_reason": report.exit_reason},
        )
    raise ServiceUnavailableError(
        f"the leakage sandbox did not complete ({report.exit_reason})",
        details={"exit_reason": report.exit_reason, "exit_code": report.exit_code},
    )


def _object_key(storage_uri: str) -> str:
    without_scheme = storage_uri.removeprefix("s3://")
    _, _, key = without_scheme.partition("/")
    if not key:
        raise NotFoundError("dataset version has no object key")
    return key


def detector_version() -> str:
    """Exposed so the API and the evaluation report agree on one value."""
    return DETECTOR_VERSION
