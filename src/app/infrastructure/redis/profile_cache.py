"""Read-through cache for dataset profiles.

**The point of this module is what it does not contain: invalidation.**

Cache invalidation is famously one of the two hard problems, and the usual
reason is that the cached value can change behind the cache's back. Here it
cannot. A `dataset_versions` row is immutable and content-addressed, and
`dataset_profiles` has a UNIQUE constraint on `dataset_version_id` — so a
version has at most one profile, that profile is computed from bytes that can
never change, and it is never updated. There is no write path that could make
a cached entry wrong, so there is no invalidation path to get wrong.

That is not a trick; it is the data model doing the work. The lesson worth
keeping is that the cheapest cache is the one whose staleness is impossible
by construction, and that this is a property you *design for* upstream rather
than defend against downstream with TTLs and busting logic.

Two consequences follow:

- The TTL is a **memory bound, not a correctness mechanism**. Redis is the
  cache, ADR-004 says it is allowed to be lossy, and nothing here must
  survive a restart. If the TTL were load-bearing for correctness this design
  would be wrong.
- Every failure mode degrades to a Postgres read. A Redis outage makes
  profile reads slower; it never makes them wrong, and it never makes them
  fail. That is why every call here swallows `RedisError` after logging it,
  which is the *opposite* of the fail-closed choice the rate limiter makes on
  auth endpoints — a cache that fails closed is just an outage with extra
  steps.
"""

from __future__ import annotations

import json
from typing import Any, cast
from uuid import UUID

import redis
from redis.exceptions import RedisError

from app.infrastructure.logging import get_logger
from app.infrastructure.metrics import PROFILE_CACHE_REQUESTS_TOTAL

_log = get_logger("app.infrastructure.profile_cache")

# Versioned key prefix. When the serialised shape changes, bumping this
# retires every old entry at once without a scan or a flush — the old keys
# simply stop being read and expire on their own. `KEYS *` to clean up is a
# blocking O(n) command on a production Redis and is never the answer.
_KEY_PREFIX = "profile:v1"


class ProfileCache:
    def __init__(self, client: redis.Redis, *, ttl_seconds: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    def get(self, dataset_version_id: UUID) -> dict[str, Any] | None:
        try:
            # redis-py types `get` as possibly-awaitable because the sync and
            # async clients share one signature. This client is the sync one
            # (constructed in api/main.py), so the cast states a fact the
            # stubs cannot express rather than papering over an unknown.
            raw = cast(bytes | str | None, self._client.get(_key(dataset_version_id)))
        except RedisError as exc:
            # Degrade, never fail. The caller falls through to Postgres.
            _log.warning("profile_cache_unavailable", operation="get", error=str(exc))
            PROFILE_CACHE_REQUESTS_TOTAL.labels(result="unavailable").inc()
            return None

        if raw is None:
            PROFILE_CACHE_REQUESTS_TOTAL.labels(result="miss").inc()
            return None

        try:
            value = json.loads(raw)
        except (ValueError, TypeError) as exc:
            # A corrupt or stale-shaped entry is treated as a miss rather
            # than an error. Redis holds no system of record, so the worst
            # case of throwing an entry away is one extra database read.
            _log.warning("profile_cache_corrupt_entry", error=str(exc))
            PROFILE_CACHE_REQUESTS_TOTAL.labels(result="corrupt").inc()
            return None

        PROFILE_CACHE_REQUESTS_TOTAL.labels(
            result="hit" if isinstance(value, dict) else "corrupt"
        ).inc()
        return value if isinstance(value, dict) else None

    def set(self, dataset_version_id: UUID, payload: dict[str, Any]) -> None:
        try:
            self._client.set(
                _key(dataset_version_id),
                json.dumps(payload, separators=(",", ":"), sort_keys=True),
                ex=self._ttl_seconds,
            )
        except RedisError as exc:
            _log.warning("profile_cache_unavailable", operation="set", error=str(exc))
        except (TypeError, ValueError) as exc:
            # A profile that cannot be serialised is a profiler bug, not a
            # cache bug. Log it loudly and keep serving — the request itself
            # already has its answer from Postgres.
            _log.error("profile_cache_unserialisable", error=str(exc))


def _key(dataset_version_id: UUID) -> str:
    # Keyed by version id alone, which is legitimate *only* because the
    # underlying row is immutable. Any mutable resource would need the key to
    # carry a version or an etag, and that requirement is exactly the
    # invalidation problem this design avoids rather than solves.
    return f"{_KEY_PREFIX}:{dataset_version_id}"
