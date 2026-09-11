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
from uuid import UUID

import pandas as pd

from app.domain.entities import DatasetFinding
from app.domain.errors import InvalidInputError, NotFoundError
from app.domain.ids import new_id
from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.domain.repositories import (
    DatasetRepository,
    ObjectStore,
    ProfileRepository,
    UnitOfWork,
)
from app.ml.leakage import DETECTOR_VERSION, LeakageContext, run_detectors
from app.ml.profiling import ParseLimits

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
        limits: ParseLimits | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._datasets = datasets
        self._profiles = profiles
        self._object_store = object_store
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

        frame = self._load(version.storage_uri)
        raw_findings = run_detectors(
            LeakageContext(frame=frame, profile=stored_profile.profile, spec=spec)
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

    def _load(self, storage_uri: str) -> pd.DataFrame:
        key = _object_key(storage_uri)
        with tempfile.TemporaryDirectory(prefix="leakage-") as scratch:
            local = Path(scratch) / "dataset.csv"
            self._object_store.download_to_file(key=key, destination=local)
            return pd.read_csv(local, nrows=self._limits.max_rows)


def _object_key(storage_uri: str) -> str:
    without_scheme = storage_uri.removeprefix("s3://")
    _, _, key = without_scheme.partition("/")
    if not key:
        raise NotFoundError("dataset version has no object key")
    return key


def detector_version() -> str:
    """Exposed so the API and the evaluation report agree on one value."""
    return DETECTOR_VERSION
