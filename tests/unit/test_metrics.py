"""Metrics instrumentation, tested where it can go wrong silently.

The one genuine footgun in Prometheus instrumentation is cardinality: a label
built from something unbounded (a path with a real id in it, a raw error
message) creates a new time series forever and can take a Prometheus server
down with its own scrape target. That is the property worth a real test —
everything else here is a thin wrapper around a well-tested client library.

Assertions are **deltas**, not absolute values: `Counter` and `Histogram`
objects are process-global, so two tests incrementing the same series in the
same pytest run must not assume they are the only ones touching it.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.api.main import create_app
from app.config import Settings
from app.infrastructure.metrics import HTTP_REQUESTS_TOTAL, PROFILE_CACHE_REQUESTS_TOTAL
from app.infrastructure.redis.profile_cache import ProfileCache

UNREACHABLE_DB = "postgresql+psycopg://user:pw@127.0.0.1:1/db"
JWT_SECRET = "unit-test-signing-key-that-is-at-least-32-chars"
S3_CREDS = {"s3_access_key": "unit-test-key", "s3_secret_key": "unit-test-secret"}


@pytest.fixture
def client():
    settings = Settings(
        _env_file=None,
        database_url=UNREACHABLE_DB,
        environment="ci",
        log_format="json",
        jwt_secret=JWT_SECRET,
        **S3_CREDS,
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _counter_value(counter: Any, **labels: str) -> float:
    """The current value of one labelled series, or 0.0 if it has none yet.

    `Counter._value.get()` rather than parsing `generate_latest()` text — this
    is the direct, private-but-stable accessor `prometheus_client`'s own test
    suite uses, and it avoids re-implementing a text-format parser just to
    read one number back.
    """
    try:
        return float(counter.labels(**labels)._value.get())
    except KeyError:
        return 0.0


# --- HTTP middleware: route templates, not raw paths --------------------------


def test_a_path_with_an_id_is_labelled_by_its_route_template(client: TestClient) -> None:
    """The footgun this test exists to catch: a raw-path label would create a
    new, permanent time series for every id anyone ever requests."""
    template = "/api/v1/investigations/{investigation_id}/plans"
    before = _counter_value(HTTP_REQUESTS_TOTAL, method="GET", path=template, status_code="401")

    first, second = uuid4(), uuid4()
    client.get(f"/api/v1/investigations/{first}/plans")
    client.get(f"/api/v1/investigations/{second}/plans")

    after = _counter_value(HTTP_REQUESTS_TOTAL, method="GET", path=template, status_code="401")
    assert after == before + 2

    # And the literal path each request actually hit was never used as a
    # label at all — there is no per-id series, only the one shared template.
    assert (
        _counter_value(
            HTTP_REQUESTS_TOTAL,
            method="GET",
            path=f"/api/v1/investigations/{first}/plans",
            status_code="401",
        )
        == 0.0
    )


def test_an_unmatched_path_is_labelled_unmatched_not_by_its_literal_value(
    client: TestClient,
) -> None:
    """A scanner probing a thousand random paths must create one series, not
    a thousand."""
    before = _counter_value(HTTP_REQUESTS_TOTAL, method="GET", path="unmatched", status_code="404")

    client.get(f"/this/path/does/not/exist/{uuid4()}")

    after = _counter_value(HTTP_REQUESTS_TOTAL, method="GET", path="unmatched", status_code="404")
    assert after == before + 1


def test_metrics_endpoint_serves_prometheus_text_format(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text


# --- profile cache: hit, miss, unavailable, corrupt ---------------------------


class _FakeRedis:
    """The minimum surface `ProfileCache` calls: `get` and `set`."""

    def __init__(self, *, value: bytes | None = None, raises: Exception | None = None) -> None:
        self._value = value
        self._raises = raises

    def get(self, key: str) -> bytes | None:
        if self._raises is not None:
            raise self._raises
        return self._value

    def set(self, key: str, value: str, ex: int) -> None:
        if self._raises is not None:
            raise self._raises


def test_a_cache_hit_is_counted() -> None:
    before = _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="hit")
    cache = ProfileCache(_FakeRedis(value=b'{"row_count": 10}'), ttl_seconds=60)

    result = cache.get(uuid4())

    assert result == {"row_count": 10}
    assert _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="hit") == before + 1


def test_a_cache_miss_is_counted() -> None:
    before = _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="miss")
    cache = ProfileCache(_FakeRedis(value=None), ttl_seconds=60)

    assert cache.get(uuid4()) is None
    assert _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="miss") == before + 1


def test_redis_being_unavailable_is_counted_and_degrades_to_none() -> None:
    before = _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="unavailable")
    cache = ProfileCache(_FakeRedis(raises=RedisError("down")), ttl_seconds=60)

    assert cache.get(uuid4()) is None
    assert _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="unavailable") == before + 1


def test_a_corrupt_entry_is_counted_and_treated_as_a_miss() -> None:
    before = _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="corrupt")
    cache = ProfileCache(_FakeRedis(value=b"not valid json"), ttl_seconds=60)

    assert cache.get(uuid4()) is None
    assert _counter_value(PROFILE_CACHE_REQUESTS_TOTAL, result="corrupt") == before + 1
