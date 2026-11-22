"""Dataset upload against real Postgres and real MinIO.

The parts worth testing here are the ones a fake object store would get
right for free: that bytes actually land in storage, that the checksum
recorded in Postgres matches the bytes that arrived, and that the storage
key never contains anything the client supplied.
"""

import hashlib
import io
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

pytestmark = pytest.mark.integration

CSV = b"customer_id,tenure_months,churn\n1,12,0\n2,3,1\n"


def _create_project(api, headers) -> str:
    response = api.post("/api/v1/projects", json={"name": "Churn"}, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(api, headers, project_id, content=CSV, filename="customer_churn.csv"):
    return api.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": (filename, content, "text/csv")},
        headers=headers,
    )


def test_upload_stores_bytes_and_records_a_matching_checksum(api, login, app_settings):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = _upload(api, headers, project_id)
    assert response.status_code == 202, response.text
    body = response.json()

    # The checksum in the response is of the bytes we actually sent.
    assert body["version"]["checksum_sha256"] == hashlib.sha256(CSV).hexdigest()
    assert body["version"]["size_bytes"] == len(CSV)
    assert body["version"]["version"] == 1
    # week 12: the version's own id, without which no client can ever reach
    # `POST /api/v1/investigations` — that endpoint takes exactly this id and
    # nothing else names a dataset version by it.
    assert UUID(body["version"]["id"])

    # And the object really is in storage, byte-identical.
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=app_settings.s3_endpoint_url,
        aws_access_key_id=app_settings.s3_access_key,
        aws_secret_access_key=app_settings.s3_secret_key,
        region_name=app_settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    keys = client.list_objects_v2(Bucket=app_settings.s3_bucket).get("Contents", [])
    assert len(keys) == 1
    stored = client.get_object(Bucket=app_settings.s3_bucket, Key=keys[0]["Key"])["Body"].read()
    assert stored == CSV


def test_storage_key_never_contains_the_client_filename(api, login, app_settings):
    # threat-model.md §93. The filename below is a traversal payload that
    # still ends in .csv, so it passes the extension check — and must still
    # never reach the key.
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = _upload(api, headers, project_id, filename="../../../etc/passwd.csv")
    assert response.status_code == 202

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=app_settings.s3_endpoint_url,
        aws_access_key_id=app_settings.s3_access_key,
        aws_secret_access_key=app_settings.s3_secret_key,
        region_name=app_settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    key = client.list_objects_v2(Bucket=app_settings.s3_bucket)["Contents"][0]["Key"]

    assert ".." not in key
    assert "passwd" not in key
    assert key.startswith(f"datasets/{project_id}/")
    assert key.endswith("/raw.csv")
    # Every segment between the prefix and the filename is a UUID we minted,
    # so nothing the client supplied can reach the key at all.
    middle = key[len(f"datasets/{project_id}/") : -len("/raw.csv")]
    dataset_id, versions_literal, version_id = middle.split("/")
    assert versions_literal == "versions"
    for segment in (dataset_id, version_id):
        UUID(segment)  # raises if it is anything else


def test_uploaded_dataset_appears_in_the_project_listing(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)
    _upload(api, headers, project_id)

    listing = api.get(f"/api/v1/projects/{project_id}/datasets", headers=headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["name"] == "customer_churn.csv"


def test_disguised_binary_is_rejected_before_it_reaches_storage(api, login, app_settings):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = _upload(api, headers, project_id, content=b"\x80\x04\x95pickle-payload")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=app_settings.s3_endpoint_url,
        aws_access_key_id=app_settings.s3_access_key,
        aws_secret_access_key=app_settings.s3_secret_key,
        region_name=app_settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    # Rejected on the first chunk, so nothing was written at all.
    assert client.list_objects_v2(Bucket=app_settings.s3_bucket).get("Contents", []) == []


def test_non_csv_extension_is_rejected(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = _upload(api, headers, project_id, filename="model.pkl")
    assert response.status_code == 422


def test_upload_to_another_users_project_is_404(api, login):
    owner_headers = login("owner@example.com")
    project_id = _create_project(api, owner_headers)

    attacker_headers = login("attacker@example.com")
    response = _upload(api, attacker_headers, project_id)

    # Same as every other cross-user access: indistinguishable from missing.
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_upload_requires_authentication(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = api.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("x.csv", CSV, "text/csv")},
    )
    assert response.status_code == 401


def test_oversize_upload_is_rejected(api, login, app_settings, monkeypatch):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    # Shrink the cap rather than actually sending 100 MB through the test.
    api.app.state.settings = app_settings.model_copy(update={"max_upload_bytes": 32})

    response = _upload(api, headers, project_id, content=b"col\n" + b"x" * 512)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"


def test_second_upload_creates_version_2_without_overwriting_version_1(api, login, app_settings):
    """Versions are append-only (ADR-007): a new upload never overwrites the
    previous object, so old evidence stays reproducible."""
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    first = _upload(api, headers, project_id)
    dataset_id = first.json()["dataset"]["id"]

    revised = b"customer_id,tenure_months,churn\n1,13,0\n2,4,1\n3,1,1\n"
    second = api.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        files={"file": ("customer_churn.csv", revised, "text/csv")},
        headers=headers,
    )

    assert second.status_code == 202, second.text
    assert second.json()["version"]["version"] == 2
    assert second.json()["version"]["checksum_sha256"] == hashlib.sha256(revised).hexdigest()

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=app_settings.s3_endpoint_url,
        aws_access_key_id=app_settings.s3_access_key,
        aws_secret_access_key=app_settings.s3_secret_key,
        region_name=app_settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    keys = sorted(
        item["Key"] for item in client.list_objects_v2(Bucket=app_settings.s3_bucket)["Contents"]
    )
    # Both versions still exist, under their own distinct keys. The assertion
    # is *distinctness*, not the shape of the key: this test used to pin
    # `/1/raw.csv` and `/2/raw.csv`, which encoded the very derivation that
    # let two racing uploads collide on one object (see the comment in
    # `application/datasets.py::upload_version`). What append-only actually
    # requires is that the earlier object is still there and still holds the
    # original bytes.
    assert len(keys) == 2
    assert len(set(keys)) == 2
    stored = {
        client.get_object(Bucket=app_settings.s3_bucket, Key=key)["Body"].read() for key in keys
    }
    assert CSV in stored
    assert revised in stored


def test_racing_uploads_for_the_same_version_lose_on_the_unique_index(api, login, monkeypatch):
    """The database arbitrates, not a read-then-check.

    `next_version_number()` is deliberately read without a lock, so two
    concurrent uploads can both compute the same answer. Forcing it to return
    an already-taken number reproduces exactly the state the loser of that
    race sees at commit time — without needing real concurrency to hit a
    narrow window.
    """
    from app.infrastructure.db.repositories import SqlAlchemyDatasetRepository

    headers = login("owner@example.com")
    project_id = _create_project(api, headers)
    dataset_id = _upload(api, headers, project_id).json()["dataset"]["id"]

    # Version 1 already exists; pretend the racing request computed it too.
    monkeypatch.setattr(SqlAlchemyDatasetRepository, "next_version_number", lambda self, d: 1)

    response = api.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        files={"file": ("customer_churn.csv", CSV, "text/csv")},
        headers=headers,
    )

    # The unique index on (dataset_id, version) rejects it, and the unit of
    # work turns that into a domain ConflictError rather than a 500.
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"
    assert "concurrently" in response.json()["error"]["message"]


def test_uploading_a_version_to_another_users_dataset_is_404(api, login):
    owner_headers = login("owner@example.com")
    project_id = _create_project(api, owner_headers)
    dataset_id = _upload(api, owner_headers, project_id).json()["dataset"]["id"]

    attacker_headers = login("attacker@example.com")
    response = api.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        files={"file": ("x.csv", CSV, "text/csv")},
        headers=attacker_headers,
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_listing_versions_returns_every_version_oldest_first(api, login):
    """Week 12: the only other place a version's id was ever exposed was the
    upload response itself — a client revisiting a dataset it uploaded
    earlier had no way to find a version's id at all. This is the read side
    of that gap.
    """
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)
    first = _upload(api, headers, project_id)
    dataset_id = first.json()["dataset"]["id"]

    revised = b"customer_id,tenure_months,churn\n1,13,0\n2,4,1\n3,1,1\n"
    second = api.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        files={"file": ("customer_churn.csv", revised, "text/csv")},
        headers=headers,
    )
    assert second.status_code == 202, second.text

    response = api.get(f"/api/v1/datasets/{dataset_id}/versions", headers=headers)

    assert response.status_code == 200
    versions = response.json()
    assert [v["version"] for v in versions] == [1, 2]
    assert versions[0]["id"] == first.json()["version"]["id"]
    assert versions[1]["id"] == second.json()["version"]["id"]


def test_listing_versions_of_another_users_dataset_is_404(api, login):
    owner_headers = login("owner@example.com")
    project_id = _create_project(api, owner_headers)
    dataset_id = _upload(api, owner_headers, project_id).json()["dataset"]["id"]

    attacker_headers = login("attacker@example.com")
    response = api.get(f"/api/v1/datasets/{dataset_id}/versions", headers=attacker_headers)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_listing_versions_requires_authentication(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)
    dataset_id = _upload(api, headers, project_id).json()["dataset"]["id"]

    assert api.get(f"/api/v1/datasets/{dataset_id}/versions").status_code == 401


def test_concurrent_versions_never_share_a_storage_key(
    api: TestClient, login, migrated_postgres_url: str
) -> None:
    """Regression: two racing uploads must not write to the same object.

    `next_version_number()` is read without a lock, so two concurrent uploads
    to the same dataset deliberately compute the *same* version number — the
    unique index arbitrates afterwards. Building the storage key from that
    number therefore guaranteed a collision, and S3 is last-write-wins: the
    winning row would record its own checksum while the object held the
    loser's bytes. Content-addressing broken, no constraint violated, nothing
    to sweep.

    Simulated rather than threaded: the race is a *key derivation* bug, so
    what has to be asserted is that two versions of one dataset never share a
    key — which is true regardless of whether they overlap in time, and is
    checkable deterministically.
    """
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    dataset = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("a.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")},
        headers=headers,
    )
    assert dataset.status_code == 202, dataset.text
    dataset_id = dataset.json()["dataset"]["id"]

    for payload in (b"a,b\n3,4\n", b"a,b\n5,6\n"):
        response = api.post(
            f"/api/v1/datasets/{dataset_id}/versions",
            files={"file": ("v.csv", io.BytesIO(payload), "text/csv")},
            headers=headers,
        )
        assert response.status_code == 202, response.text

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        uris = (
            connection.execute(
                text("SELECT storage_uri FROM dataset_versions WHERE dataset_id = :d"),
                {"d": dataset_id},
            )
            .scalars()
            .all()
        )
    engine.dispose()

    assert len(uris) == 3
    assert len(set(uris)) == 3, f"two versions share a storage key: {uris}"
    # And no key may be derivable from the version number, which is precisely
    # the value two racing uploads agree on. Every key carries this attempt's
    # own UUID instead.
    assert all("/versions/" in uri for uri in uris)
    assert not any(f"/{n}/raw.csv" in uri for uri in uris for n in (1, 2, 3))
