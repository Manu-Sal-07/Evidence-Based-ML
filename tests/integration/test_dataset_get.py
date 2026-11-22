"""`GET /api/v1/datasets/{dataset_id}` — `01 roadmap.md` 15.6.

`DatasetService.get_owned_dataset` already existed; week 14 used it
internally to resolve ownership before writing an audit row, and this is
its first HTTP route.
"""

from __future__ import annotations

import io
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

pytestmark = [pytest.mark.integration, pytest.mark.security]

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


@pytest.fixture
def owned_dataset(api: TestClient, login):  # type: ignore[no-untyped-def]
    headers = login("dataset-get-owner@example.com")
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers).json()
    upload = api.post(
        f"/api/v1/projects/{project['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    ).json()
    return headers, upload["dataset"]["id"]


def test_the_owner_can_read_their_dataset(api: TestClient, owned_dataset) -> None:
    headers, dataset_id = owned_dataset
    response = api.get(f"/api/v1/datasets/{dataset_id}", headers=headers)
    assert response.status_code == 200
    assert response.json()["id"] == dataset_id


def test_a_foreign_dataset_is_indistinguishable_from_missing(
    api: TestClient, login, owned_dataset
) -> None:
    intruder = login("dataset-get-intruder@example.com")
    _headers, dataset_id = owned_dataset

    foreign = api.get(f"/api/v1/datasets/{dataset_id}", headers=intruder)
    missing = api.get(f"/api/v1/datasets/{uuid4()}", headers=intruder)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_dataset_get_requires_authentication(api: TestClient, owned_dataset) -> None:
    _headers, dataset_id = owned_dataset
    assert api.get(f"/api/v1/datasets/{dataset_id}").status_code == 401
