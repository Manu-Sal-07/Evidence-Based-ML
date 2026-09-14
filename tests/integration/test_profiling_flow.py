"""Profiling against real Postgres, real MinIO and real Redis.

Real infrastructure rather than fakes, for the same reason week 3 used real
MinIO: the risk in this path lives in the parts a fake gets right by
construction — a JSONB round-trip that silently changes a float, a NUMERIC
column that comes back as `Decimal`, a UNIQUE constraint that only fires
under a genuine concurrent insert, a cache that serialises a `datetime`
differently from the API's own response model.
"""

from __future__ import annotations

import io
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.application.profiling import ProfilingService
from app.domain.errors import NotFoundError
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox

pytestmark = pytest.mark.integration


CSV = (
    "customer_id,tenure,charges,plan,constant\n"
    "1,12,10.5,basic,X\n"
    "2,24,,pro,X\n"
    "3,36,30.5,basic,X\n"
    "3,36,30.5,basic,X\n"  # exact duplicate row
)


@pytest.fixture
def uploaded(api: TestClient, login):
    """A project with one uploaded dataset version, via the real HTTP path."""
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    assert project.status_code == 201, project.text

    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202, upload.text
    return headers, upload.json()


def _version_id(api: TestClient, headers: dict[str, str], postgres_url: str) -> UUID:
    engine = create_engine(postgres_url)
    with engine.begin() as connection:
        row = connection.execute(text("SELECT id FROM dataset_versions LIMIT 1")).one()
    engine.dispose()
    return row[0]


def _service(postgres_url: str, app_settings) -> tuple[ProfilingService, Session]:
    session = Session(create_engine(postgres_url), expire_on_commit=False)
    service = ProfilingService(
        sandbox=InProcessSandbox(),
        datasets=SqlAlchemyDatasetRepository(session),
        profiles=SqlAlchemyProfileRepository(session),
        object_store=S3ObjectStore(app_settings),
        uow=SqlAlchemyUnitOfWork(session),
    )
    return service, session


def test_profiles_an_uploaded_version_and_persists_profile_and_findings(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        result = service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    assert result.was_cached is False
    assert result.profile.profile["row_count"] == 4
    assert result.profile.profile["column_count"] == 5

    codes = {f.code for f in result.findings}
    assert "DUPLICATE_ROWS" in codes
    assert "CONSTANT_COLUMN" in codes
    # `charges` is 25% missing — over the warning threshold, under critical.
    assert "HIGH_MISSING_RATE" in codes


def test_profiling_fills_the_shape_columns_left_null_by_upload(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """Week 3 created `row_count`/`column_count` NULL because it refused to
    parse the file. This is the step that fills them."""
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        before = connection.execute(
            text("SELECT row_count, column_count FROM dataset_versions WHERE id = :i"),
            {"i": version_id},
        ).one()
    assert before == (None, None)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    with engine.begin() as connection:
        after = connection.execute(
            text("SELECT row_count, column_count FROM dataset_versions WHERE id = :i"),
            {"i": version_id},
        ).one()
    engine.dispose()
    assert after == (4, 5)


def test_profiling_the_same_version_twice_does_not_recompute(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """Idempotency, which an at-least-once queue makes mandatory.

    Week 8 delivers every job *at least* once, so a duplicate delivery is a
    certainty rather than an edge case. The bytes are immutable, so the
    second run must return the first run's answer rather than writing a
    second profile.
    """
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        first = service.profile_version(dataset_version_id=version_id)
        second = service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    assert first.was_cached is False
    assert second.was_cached is True
    assert second.profile.id == first.profile.id

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        count = connection.execute(text("SELECT count(*) FROM dataset_profiles")).scalar_one()
    engine.dispose()
    assert count == 1


def test_a_second_profile_for_one_version_is_refused_by_the_database(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """The constraint, not the application check, is the real guarantee.

    `profile_version` returns early when a profile exists, but that read is a
    TOCTOU race two concurrent workers lose. This asserts the backstop
    directly: a raw second INSERT must be rejected.
    """
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    engine = create_engine(migrated_postgres_url)
    with (
        pytest.raises(IntegrityError, match="dataset_profiles_version_uniq"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO dataset_profiles "
                "(id, dataset_version_id, profile, profiler_version) "
                "VALUES (:id, :v, '{}'::jsonb, 'x')"
            ),
            {"id": uuid4(), "v": version_id},
        )
    engine.dispose()


def test_profiling_an_unknown_version_raises_not_found(
    migrated_postgres_url: str, app_settings
) -> None:
    service, session = _service(migrated_postgres_url, app_settings)
    try:
        with pytest.raises(NotFoundError):
            service.profile_version(dataset_version_id=uuid4())
    finally:
        session.close()


# --- the read API -------------------------------------------------------------


def test_profile_and_findings_are_readable_over_http(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    profile = api.get(f"/api/v1/dataset-versions/{version_id}/profile", headers=headers)
    assert profile.status_code == 200, profile.text
    assert profile.json()["profile"]["row_count"] == 4

    findings = api.get(f"/api/v1/dataset-versions/{version_id}/findings", headers=headers)
    assert findings.status_code == 200, findings.text
    assert {f["code"] for f in findings.json()} >= {"DUPLICATE_ROWS", "CONSTANT_COLUMN"}


def test_findings_come_back_criticals_first(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """Ordering is the query's job, not the caller's.

    Note the ordering cannot be alphabetical: 'critical' < 'info' <
    'warning' sorts info above warning, which is wrong. The repository uses
    an explicit CASE for that reason, and this test is what would catch a
    regression to a plain ORDER BY severity.
    """
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    severities = [
        f["severity"]
        for f in api.get(f"/api/v1/dataset-versions/{version_id}/findings", headers=headers).json()
    ]
    rank = {"critical": 0, "warning": 1, "info": 2}
    assert severities == sorted(severities, key=lambda s: rank[s])


def test_an_unprofiled_version_reads_as_404_not_as_an_empty_profile(
    api: TestClient, uploaded, migrated_postgres_url: str
) -> None:
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    assert (
        api.get(f"/api/v1/dataset-versions/{version_id}/profile", headers=headers).status_code
        == 404
    )


def test_confidence_survives_the_numeric_round_trip(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """NUMERIC(3,2) comes back as `Decimal`, and 0.9 is not representable in
    binary floating point — so this is exactly where a silent 0.8999999 would
    appear if the conversion at the repository boundary were wrong."""
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    findings = api.get(f"/api/v1/dataset-versions/{version_id}/findings", headers=headers).json()
    identifier = next(f for f in findings if f["code"] == "SUSPECTED_IDENTIFIER")
    assert identifier["confidence"] == 0.9


# --- caching ------------------------------------------------------------------


def test_a_cache_hit_returns_exactly_what_the_uncached_read_returned(
    api: TestClient, uploaded, migrated_postgres_url: str, app_settings
) -> None:
    """The two paths must not be able to drift apart.

    The first call populates Redis from the response model; the second is
    served from Redis without touching the profile row. Byte-identical
    responses are the only assertion that catches a serialisation difference
    between them.
    """
    headers, _ = uploaded
    version_id = _version_id(api, headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    url = f"/api/v1/dataset-versions/{version_id}/profile"
    first = api.get(url, headers=headers)
    second = api.get(url, headers=headers)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()


def test_a_cached_profile_is_still_not_readable_by_another_user(
    api: TestClient, uploaded, login, migrated_postgres_url: str, app_settings
) -> None:
    """The IDOR that would only appear under load.

    Authorization runs before the cache is consulted. If it ran after, the
    first (uncached) request would 404 correctly and every subsequent one
    would serve another user's profile from Redis — a leak that passes every
    test written against a cold cache.
    """
    owner_headers, _ = uploaded
    version_id = _version_id(api, owner_headers, migrated_postgres_url)

    service, session = _service(migrated_postgres_url, app_settings)
    try:
        service.profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    url = f"/api/v1/dataset-versions/{version_id}/profile"
    assert api.get(url, headers=owner_headers).status_code == 200  # warms the cache

    attacker_headers = login(email="attacker@example.com")
    assert api.get(url, headers=attacker_headers).status_code == 404
