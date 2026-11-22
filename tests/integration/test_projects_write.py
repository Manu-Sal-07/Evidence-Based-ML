"""`PATCH`/`DELETE /api/v1/projects/{id}` — `01 roadmap.md` 15.6.

`DELETE` is soft: `projects.deleted_at`, a column and a partial index built
in week 2/3 with no writer until now (found while designing this endpoint —
see `PROGRESS.md`, Week 15). Nothing cascades; a project with real history
underneath it deletes exactly as cleanly as an empty one, and that is the
property these tests are actually here to pin — the alternative design
(hard delete via the existing `ON DELETE CASCADE` FKs) would have destroyed
that history, which is why it was not what got built.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

pytestmark = [pytest.mark.integration, pytest.mark.security]

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


def _create_project(api: TestClient, headers: dict[str, str], name: str = "Churn analysis") -> str:
    response = api.post("/api/v1/projects", json={"name": name}, headers=headers)
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


# --- PATCH ----------------------------------------------------------------


def test_the_owner_can_rename_their_project(api: TestClient, login) -> None:
    headers = login("patch-owner@example.com")
    project_id = _create_project(api, headers)

    response = api.patch(
        f"/api/v1/projects/{project_id}", json={"name": "Renamed"}, headers=headers
    )
    assert response.status_code == 200
    assert response.json()["name"] == "Renamed"
    assert api.get(f"/api/v1/projects/{project_id}", headers=headers).json()["name"] == "Renamed"


def test_patching_only_description_leaves_the_name_alone(api: TestClient, login) -> None:
    headers = login("patch-partial@example.com")
    project_id = _create_project(api, headers, name="Untouched name")

    response = api.patch(
        f"/api/v1/projects/{project_id}", json={"description": "new description"}, headers=headers
    )
    assert response.status_code == 200
    assert response.json()["name"] == "Untouched name"
    assert response.json()["description"] == "new description"


def test_an_empty_patch_body_is_rejected(api: TestClient, login) -> None:
    """Neither field sent: nothing to do, and a silent 200 that changed
    nothing would be a confusing success."""
    headers = login("patch-empty@example.com")
    project_id = _create_project(api, headers)

    response = api.patch(f"/api/v1/projects/{project_id}", json={}, headers=headers)
    assert response.status_code == 422


def test_a_foreign_user_cannot_patch_someone_elses_project(api: TestClient, login) -> None:
    owner = login("patch-victim@example.com")
    project_id = _create_project(api, owner, name="Victim's project")

    intruder = login("patch-intruder@example.com")
    response = api.patch(
        f"/api/v1/projects/{project_id}", json={"name": "Hijacked"}, headers=intruder
    )
    assert response.status_code == 404

    # Untouched.
    assert api.get(f"/api/v1/projects/{project_id}", headers=owner).json()["name"] == (
        "Victim's project"
    )


def test_patch_requires_authentication(api: TestClient, login) -> None:
    headers = login("patch-auth@example.com")
    project_id = _create_project(api, headers)
    assert api.patch(f"/api/v1/projects/{project_id}", json={"name": "x"}).status_code == 401


# --- DELETE -----------------------------------------------------------------


def test_deleting_an_empty_project_hides_it_from_every_read(api: TestClient, login) -> None:
    headers = login("delete-empty@example.com")
    project_id = _create_project(api, headers)

    response = api.delete(f"/api/v1/projects/{project_id}", headers=headers)
    assert response.status_code == 204

    assert api.get(f"/api/v1/projects/{project_id}", headers=headers).status_code == 404
    assert api.get("/api/v1/projects", headers=headers).json() == []


def test_deleting_a_project_with_real_history_does_not_cascade(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """The point of the soft-delete decision, pinned directly: a dataset
    version underneath a deleted project still has a row, still has bytes,
    and the checksum that made it verifiable is untouched."""
    headers = login("delete-nonempty@example.com")
    project_id = _create_project(api, headers)
    upload = api.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    ).json()
    dataset_version_id = upload["version"]["id"]
    checksum = upload["version"]["checksum_sha256"]

    response = api.delete(f"/api/v1/projects/{project_id}", headers=headers)
    assert response.status_code == 204

    engine = create_engine(migrated_postgres_url)
    try:
        with engine.begin() as connection:
            row = connection.execute(
                text("SELECT checksum_sha256 FROM dataset_versions WHERE id = :id"),
                {"id": dataset_version_id},
            ).one()
    finally:
        engine.dispose()
    assert row.checksum_sha256.hex() == checksum

    # The project itself is gone from every read the API offers.
    assert api.get(f"/api/v1/projects/{project_id}", headers=headers).status_code == 404


def test_a_foreign_user_cannot_delete_someone_elses_project(api: TestClient, login) -> None:
    owner = login("delete-victim@example.com")
    project_id = _create_project(api, owner)

    intruder = login("delete-intruder@example.com")
    response = api.delete(f"/api/v1/projects/{project_id}", headers=intruder)
    assert response.status_code == 404

    # Still there for its real owner.
    assert api.get(f"/api/v1/projects/{project_id}", headers=owner).status_code == 200


def test_deleting_twice_is_the_same_404_the_second_time(api: TestClient, login) -> None:
    headers = login("delete-twice@example.com")
    project_id = _create_project(api, headers)

    assert api.delete(f"/api/v1/projects/{project_id}", headers=headers).status_code == 204
    second = api.delete(f"/api/v1/projects/{project_id}", headers=headers)
    assert second.status_code == 404


def test_delete_requires_authentication(api: TestClient, login) -> None:
    headers = login("delete-auth@example.com")
    project_id = _create_project(api, headers)
    assert api.delete(f"/api/v1/projects/{project_id}").status_code == 401
