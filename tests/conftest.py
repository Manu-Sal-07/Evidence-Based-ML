"""Shared fixtures for tests that need a real database.

Lives at the tests/ root rather than under tests/integration/ so that
tests/security/ — a first-class package per the threat model — can use the
same real Postgres and the same app instance. Fixtures are lazy, so unit
tests that never request them never start a container.

Not SQLite, and not a shared dev database. SQLite would silently accept
things Postgres rejects (and lacks the triggers, JSONB and constraints this
schema is built on), so a green SQLite suite would prove nothing about
production. A shared dev database makes tests order-dependent and lets one
failing run poison the next.
"""

import os
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import boto3
import pytest
from alembic import command
from alembic.config import Config
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from testcontainers.core.container import DockerContainer
from testcontainers.postgres import PostgresContainer

from app.api.main import create_app
from app.config import Settings, get_settings

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"

JWT_SECRET = "integration-test-signing-key-at-least-32-chars"
MINIO_IMAGE = "chainguard/minio:latest"
PASSWORD = "correct-horse-battery-staple"
S3_BUCKET = "test-datasets"


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    # Session-scoped: starting a container costs seconds, and every test
    # here is happy to share one as long as it cleans up after itself.
    with PostgresContainer("postgres:16", driver="psycopg") as container:
        yield container.get_connection_url()


@pytest.fixture(scope="session")
def migrated_postgres_url(postgres_url: str) -> str:
    """Apply the real migrations once, then hand out the URL.

    Deliberately not `Base.metadata.create_all`: that would test a schema
    the migrations never produced, and the migrations are what actually runs
    in production.
    """
    # env.py builds the full Settings, so every required field needs a value. Locally a developer's
    # .env supplied the secrets; CI has no .env, and every migrated test errored at setup there.
    values = {
        "DATABASE_URL": postgres_url,
        "JWT_SECRET": JWT_SECRET,
        "S3_ACCESS_KEY": "minioadmin",
        "S3_SECRET_KEY": "minioadmin",
    }
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    get_settings.cache_clear()
    try:
        command.upgrade(Config(str(ALEMBIC_INI)), "head")
    finally:
        for key, value in previous.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value
        get_settings.cache_clear()
    return postgres_url


@pytest.fixture
def clean_tables(migrated_postgres_url: str, minio_endpoint: str, redis_url: str) -> Iterator[None]:
    """Reset both stores between tests so ordering can never matter.

    Postgres alone is not enough: objects left in the bucket by an earlier
    test made "nothing was written" assertions pass or fail depending on
    what ran before them.
    """
    yield
    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        # `audit_logs` refuses TRUNCATE by trigger (migration d7a2e5f1c083),
        # and `TRUNCATE users ... CASCADE` reaches it through the actor FK. The
        # table owner can switch the guard off — which is exactly the limit
        # that migration states: the trigger stops application bugs, not
        # someone holding the owner's credentials. Inside one transaction,
        # so the guard is back on before anything else can see the table.
        connection.execute(text("ALTER TABLE audit_logs DISABLE TRIGGER USER"))
        connection.execute(
            text(
                "TRUNCATE metrics, experiment_runs, experiments, jobs, "
                "checkpoints, checkpoint_blobs, checkpoint_writes, "
                "executions, plan_versions, plans, investigations, datasets, projects, "
                "refresh_tokens, audit_logs, users RESTART IDENTITY CASCADE"
            )
        )
        connection.execute(text("ALTER TABLE audit_logs ENABLE TRIGGER USER"))
    engine.dispose()

    client = boto3.client(
        "s3",
        endpoint_url=minio_endpoint,
        aws_access_key_id="minioadmin",
        aws_secret_access_key="minioadmin",
        region_name="us-east-1",
        config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    try:
        listed = client.list_objects_v2(Bucket=S3_BUCKET).get("Contents", [])
        if listed:
            client.delete_objects(
                Bucket=S3_BUCKET,
                Delete={"Objects": [{"Key": item["Key"]} for item in listed]},
            )
    except ClientError:
        # Bucket may not exist yet if a test never uploaded anything.
        pass

    # Rate-limit counters too. Every test client shares one source IP, so
    # without this the tenth auth request in the whole suite starts getting
    # 429s — and the failure lands in whichever test happens to run then.
    import redis as redis_lib

    redis_client = redis_lib.Redis.from_url(redis_url)
    for key in redis_client.scan_iter("ratelimit:*"):
        redis_client.delete(key)
    # Cached profiles too. A profile survives a Postgres TRUNCATE if it is
    # still in Redis, so without this a test asserting "no profile yet" would
    # pass or fail depending on what ran before it — the same leakage bug
    # week 3 found with MinIO objects, in a different store.
    for key in redis_client.scan_iter("profile:*"):
        redis_client.delete(key)
    redis_client.close()


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    container = DockerContainer("redis:7-alpine").with_exposed_ports(6379)
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        url = f"redis://{host}:{port}/0"
        _wait_until_redis_ready(url)
        yield url


def _wait_until_redis_ready(url: str, timeout_seconds: int = 30) -> None:
    import redis as redis_lib

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if redis_lib.Redis.from_url(url, socket_connect_timeout=1).ping():
                return
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(0.3)
    raise TimeoutError(f"redis at {url} did not become ready")


def _wait_until_healthy(url: str, timeout_seconds: int = 60) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:  # noqa: S310
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - any failure means "not up yet"
            last_error = exc
        time.sleep(0.5)
    raise TimeoutError(f"{url} did not become healthy in {timeout_seconds}s: {last_error}")


@pytest.fixture(scope="session")
def minio_endpoint() -> Iterator[str]:
    """A real MinIO, not a mock or moto.

    The upload path's whole risk is in streaming, multipart behaviour and
    signature handling — precisely the parts a fake would get right by
    construction and therefore never test.
    """
    container = (
        # minio/minio stopped being pullable (Docker Hub: "repository does not exist";
        # quay.io: 401), so this is Chainguard's build of the same server. Its default
        # uid 65532 cannot initialise a data dir in the container fs; root is harmless
        # in a throwaway test container.
        DockerContainer(MINIO_IMAGE)
        .with_kwargs(user="0")
        .with_env("MINIO_ROOT_USER", "minioadmin")
        .with_env("MINIO_ROOT_PASSWORD", "minioadmin")
        .with_command("server /data")
        .with_exposed_ports(9000)
    )
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(9000)
        endpoint = f"http://{host}:{port}"
        # Poll the health endpoint rather than matching log text: MinIO's
        # startup banner changes between releases, so a log predicate is a
        # test that breaks on an image bump for no real reason.
        _wait_until_healthy(f"{endpoint}/minio/health/live")
        # The test harness provisions the bucket, because the application
        # deliberately only does so in local dev — in ci/production that is
        # infrastructure's job, and the app's credentials may not even hold
        # s3:CreateBucket. Creating it here keeps the test faithful to how
        # production actually gets its bucket.
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id="minioadmin",
            aws_secret_access_key="minioadmin",
            region_name="us-east-1",
            config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        client.create_bucket(Bucket=S3_BUCKET)
        yield endpoint


@pytest.fixture
def app_settings(migrated_postgres_url: str, minio_endpoint: str, redis_url: str) -> Settings:
    return Settings(
        _env_file=None,
        database_url=migrated_postgres_url,
        environment="ci",
        jwt_secret=JWT_SECRET,
        s3_endpoint_url=minio_endpoint,
        s3_access_key="minioadmin",
        s3_secret_key="minioadmin",
        s3_bucket=S3_BUCKET,
        # The containerized Redis, not the developer's docker-compose one:
        # tests must neither depend on nor pollute a shared local instance.
        redis_url=redis_url,
    )


@pytest.fixture
def api(app_settings: Settings, clean_tables: None) -> Iterator[TestClient]:
    # https, not http: environment="ci" sets the refresh cookie Secure, and a
    # Secure cookie is not sent back over plain http — exactly as a browser
    # would behave. Testing over http would have silently exercised a
    # different cookie policy than the one that ships.
    with TestClient(create_app(app_settings), base_url="https://testserver") as client:
        yield client


@pytest.fixture
def password() -> str:
    return PASSWORD


@pytest.fixture
def login(api: TestClient):
    """Register a user, log in, and return ready-to-use auth headers.

    A fixture rather than an importable helper because `tests/` is
    deliberately not a package — see the pytest note in pyproject.toml.
    """

    def _login(email: str = "sri@example.com") -> dict[str, str]:
        registered = api.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
        assert registered.status_code == 201, registered.text

        logged_in = api.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
        assert logged_in.status_code == 200, logged_in.text
        return {"Authorization": f"Bearer {logged_in.json()['access_token']}"}

    return _login
