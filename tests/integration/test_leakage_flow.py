"""Leakage detection against real Postgres and MinIO.

The unit tests cover the statistics. What only real infrastructure can cover
is persistence: that a leakage re-run does not destroy the profiler's
findings, that a `NUMERIC(3,2)` confidence survives the round trip, and that
the severity CHECK accepts every severity the detectors actually emit.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.application.leakage import LeakageService
from app.application.profiling import ProfilingService
from app.domain.errors import InvalidInputError, NotFoundError
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox

pytestmark = pytest.mark.integration


def _csv() -> str:
    """A dataset with a re-encoded target, a temporal violation, and a
    constant column — so one upload exercises both detector families."""
    rows = ["customer_id,tenure,churn,churn_status,decision_date,activity_date,constant"]
    for i in range(200):
        churn = i % 3 == 0
        decision = f"2024-01-{(i % 28) + 1:02d}"
        # Activity is recorded after the decision date for churned rows.
        activity = f"2024-03-{(i % 28) + 1:02d}" if churn else f"2023-12-{(i % 28) + 1:02d}"
        rows.append(
            f"{i + 1},{i % 60},{int(churn)},{'CHURNED' if churn else 'ACTIVE'},"
            f"{decision},{activity},X"
        )
    return "\n".join(rows) + "\n"


@pytest.fixture
def profiled(api: TestClient, login, migrated_postgres_url: str, app_settings):
    """Upload, profile, and hand back the version id — the real ordering."""
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    assert project.status_code == 201, project.text
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(_csv().encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202, upload.text

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        version_id = connection.execute(
            text("SELECT id FROM dataset_versions LIMIT 1")
        ).scalar_one()
    engine.dispose()

    session = Session(create_engine(migrated_postgres_url), expire_on_commit=False)
    try:
        ProfilingService(
            sandbox=InProcessSandbox(),
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            object_store=S3ObjectStore(app_settings),
            uow=SqlAlchemyUnitOfWork(session),
        ).profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    return headers, version_id


def _leakage_service(postgres_url: str, app_settings) -> tuple[LeakageService, Session]:
    session = Session(create_engine(postgres_url), expire_on_commit=False)
    service = LeakageService(
        datasets=SqlAlchemyDatasetRepository(session),
        profiles=SqlAlchemyProfileRepository(session),
        object_store=S3ObjectStore(app_settings),
        uow=SqlAlchemyUnitOfWork(session),
        # Week 12.5 moved the CSV parse inside the sandbox, so the service
        # now needs one. `InProcessSandbox` drives the same `runner.main`
        # over the same JSON contract — the code path is real, only the
        # walls are missing, which is what these tests care about.
        sandbox=InProcessSandbox(),
    )
    return service, session


def test_detects_and_persists_leakage_findings(
    profiled, migrated_postgres_url: str, app_settings
) -> None:
    _headers, version_id = profiled
    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        result = service.detect(
            dataset_version_id=version_id,
            task_type="binary_classification",
            target="churn",
            time_column="decision_date",
        )
    finally:
        session.close()

    codes = {(f.code, f.column_name) for f in result.findings}
    assert ("LEAKAGE_TARGET_DUPLICATE", "churn_status") in codes
    assert ("LEAKAGE_TEMPORAL", "activity_date") in codes
    assert result.spec.time_column == "decision_date"


def test_a_leakage_run_does_not_destroy_the_profilers_findings(
    profiled, migrated_postgres_url: str, app_settings
) -> None:
    """The data-loss bug an unscoped delete would cause.

    A version accumulates findings from several detector families. Deleting
    every finding for the version before inserting leakage results would
    silently wipe the structural findings profiling wrote on upload — and no
    test of the *leakage* findings would ever notice.
    """
    _headers, version_id = profiled
    engine = create_engine(migrated_postgres_url)

    with engine.begin() as connection:
        structural_before = connection.execute(
            text(
                "SELECT count(*) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND detector = 'structural_profile'"
            ),
            {"v": version_id},
        ).scalar_one()
    assert structural_before > 0, "the fixture should have produced structural findings"

    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        service.detect(
            dataset_version_id=version_id,
            task_type="binary_classification",
            target="churn",
            time_column="decision_date",
        )
    finally:
        session.close()

    with engine.begin() as connection:
        structural_after = connection.execute(
            text(
                "SELECT count(*) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND detector = 'structural_profile'"
            ),
            {"v": version_id},
        ).scalar_one()
        leakage_count = connection.execute(
            text(
                "SELECT count(*) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND detector = 'leakage'"
            ),
            {"v": version_id},
        ).scalar_one()
    engine.dispose()

    assert structural_after == structural_before
    assert leakage_count > 0


def test_re_running_replaces_leakage_findings_rather_than_appending(
    profiled, migrated_postgres_url: str, app_settings
) -> None:
    _headers, version_id = profiled

    for _ in range(2):
        service, session = _leakage_service(migrated_postgres_url, app_settings)
        try:
            service.detect(
                dataset_version_id=version_id,
                task_type="binary_classification",
                target="churn",
                time_column="decision_date",
            )
        finally:
            session.close()

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        rows = connection.execute(
            text(
                "SELECT count(*) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND detector = 'leakage'"
            ),
            {"v": version_id},
        ).scalar_one()
        distinct = connection.execute(
            text(
                "SELECT count(DISTINCT (code, column_name)) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND detector = 'leakage'"
            ),
            {"v": version_id},
        ).scalar_one()
    engine.dispose()

    assert rows == distinct, "a second run duplicated findings instead of replacing them"


def test_every_severity_the_detectors_emit_satisfies_the_check_constraint(
    profiled, migrated_postgres_url: str, app_settings
) -> None:
    """The severity CHECK is `IN ('info','warning','critical')`.

    The advisory detector emits `info`, which no earlier week ever wrote —
    so this is the first time that branch of the constraint is exercised
    against a real database.
    """
    _headers, version_id = profiled
    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        service.detect(
            dataset_version_id=version_id,
            task_type="binary_classification",
            target="churn",
            time_column="decision_date",
        )
    finally:
        session.close()

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        severities = (
            connection.execute(
                text(
                    "SELECT DISTINCT severity FROM dataset_findings "
                    "WHERE dataset_version_id = :v AND detector = 'leakage'"
                ),
                {"v": version_id},
            )
            .scalars()
            .all()
        )
    engine.dispose()

    assert severities
    assert set(severities) <= {"info", "warning", "critical"}


def test_leakage_findings_are_readable_over_the_existing_http_endpoint(
    api: TestClient, profiled, migrated_postgres_url: str, app_settings
) -> None:
    """No new endpoint needed, and that is the design point.

    Leakage findings land in `dataset_findings` beside the structural ones,
    carrying a different `detector`. Week 4's route already serves them, so
    adding a detector family adds rows rather than API surface.
    """
    headers, version_id = profiled
    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        service.detect(
            dataset_version_id=version_id,
            task_type="binary_classification",
            target="churn",
            time_column="decision_date",
        )
    finally:
        session.close()

    response = api.get(f"/api/v1/dataset-versions/{version_id}/findings", headers=headers)
    assert response.status_code == 200, response.text
    findings = response.json()

    assert {f["detector"] for f in findings} == {"structural_profile", "leakage"}
    # Criticals first, from the CASE ordering in the repository.
    assert findings[0]["severity"] == "critical"
    temporal = next(f for f in findings if f["code"] == "LEAKAGE_TEMPORAL")
    assert temporal["confidence"] == 1.0


def test_detection_requires_a_profile(
    api: TestClient, login, migrated_postgres_url: str, app_settings
) -> None:
    """`hld.md` §4.2's ordering, enforced rather than assumed.

    The detectors read `identifier_rate` and `semantic_type` from the
    profile. Running without one would mean re-deriving week 4's conclusions
    here and letting the two drift.
    """
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(_csv().encode()), "text/csv")},
        headers=headers,
    )
    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        version_id = connection.execute(
            text("SELECT id FROM dataset_versions LIMIT 1")
        ).scalar_one()
    engine.dispose()

    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        with pytest.raises(InvalidInputError, match="has not been profiled"):
            service.detect(
                dataset_version_id=version_id,
                task_type="binary_classification",
                target="churn",
            )
    finally:
        session.close()


def test_an_unknown_version_raises_not_found(migrated_postgres_url: str, app_settings) -> None:
    from uuid import uuid4

    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        with pytest.raises(NotFoundError):
            service.detect(
                dataset_version_id=uuid4(),
                task_type="binary_classification",
                target="churn",
            )
    finally:
        session.close()


def test_an_invalid_target_is_rejected_before_the_file_is_downloaded(
    profiled, migrated_postgres_url: str, app_settings
) -> None:
    """A bad target costs nothing to detect. Downloading 100 MB first would
    be spending real money to reach the same answer."""
    _headers, version_id = profiled
    service, session = _leakage_service(migrated_postgres_url, app_settings)
    try:
        with pytest.raises(InvalidInputError, match="target column is not present"):
            service.detect(
                dataset_version_id=version_id,
                task_type="binary_classification",
                target="does_not_exist",
            )
    finally:
        session.close()
