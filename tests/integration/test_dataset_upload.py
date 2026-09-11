"""Dataset upload against real Postgres and real MinIO.

The parts worth testing here are the ones a fake object store would get
right for free: that bytes actually land in storage, that the checksum
recorded in Postgres matches the bytes that arrived, and that the storage
key never contains anything the client supplied.
"""

import hashlib

import pytest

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
    assert response.status_code == 201, response.text
    body = response.json()

    # The checksum in the response is of the bytes we actually sent.
    assert body["version"]["checksum_sha256"] == hashlib.sha256(CSV).hexdigest()
    assert body["version"]["size_bytes"] == len(CSV)
    assert body["version"]["version"] == 1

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
    assert response.status_code == 201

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
    assert key.endswith("/1/raw.csv")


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

    assert second.status_code == 201, second.text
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
    # Both versions still exist, under their own keys.
    assert len(keys) == 2
    assert keys[0].endswith("/1/raw.csv")
    assert keys[1].endswith("/2/raw.csv")
    assert client.get_object(Bucket=app_settings.s3_bucket, Key=keys[0])["Body"].read() == CSV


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
