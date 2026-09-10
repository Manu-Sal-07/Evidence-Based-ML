"""Rate limiting.

`test_rate_limits.py` from the threat model's named suite (§60): auth
endpoints throttled, and the deliberate asymmetry in what happens when Redis
itself is down.
"""

import pytest
import redis
from redis.exceptions import RedisError

from app.domain.errors import ServiceUnavailableError
from app.infrastructure.redis.rate_limiter import RateLimiter

pytestmark = pytest.mark.security


class _BrokenRedis:
    """Stands in for Redis being unreachable."""

    def register_script(self, script: str):
        def _raise(keys=None, args=None):
            raise RedisError("connection refused")

        return _raise


def _limiter(url: str) -> RateLimiter:
    return RateLimiter(redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2))


@pytest.mark.integration
def test_requests_are_allowed_up_to_the_limit_then_refused(redis_url):
    limiter = _limiter(redis_url)

    decisions = [
        limiter.check(key="test:allow", limit=3, window_seconds=60, fail_closed=True)
        for _ in range(5)
    ]

    assert [d.allowed for d in decisions] == [True, True, True, False, False]


@pytest.mark.integration
def test_separate_keys_have_separate_budgets(redis_url):
    # One caller exhausting their budget must not lock out everyone else.
    limiter = _limiter(redis_url)
    for _ in range(3):
        limiter.check(key="test:caller-a", limit=3, window_seconds=60, fail_closed=True)

    other = limiter.check(key="test:caller-b", limit=3, window_seconds=60, fail_closed=True)
    assert other.allowed is True


@pytest.mark.integration
def test_the_window_key_is_given_a_ttl(redis_url):
    # The reason the counter lives inside a Lua script: INCR followed by a
    # separate EXPIRE can lose the EXPIRE and lock a caller out forever.
    client = redis.Redis.from_url(redis_url)
    limiter = RateLimiter(client)
    limiter.check(key="test:ttl", limit=5, window_seconds=42, fail_closed=True)

    assert 0 < client.ttl("test:ttl") <= 42


def test_auth_endpoints_fail_closed_when_redis_is_down():
    # hld.md §6: no limiter means no brute-force defence, so refuse.
    limiter = RateLimiter(_BrokenRedis())

    with pytest.raises(ServiceUnavailableError):
        limiter.check(key="auth:1.2.3.4", limit=10, window_seconds=60, fail_closed=True)


def test_read_endpoints_fail_open_when_redis_is_down():
    # Availability is preserved for endpoints nobody brute-forces. The
    # alarm is logged rather than swallowed.
    limiter = RateLimiter(_BrokenRedis())

    decision = limiter.check(key="read:1.2.3.4", limit=10, window_seconds=60, fail_closed=False)
    assert decision.allowed is True


@pytest.mark.integration
def test_login_endpoint_returns_429_once_the_budget_is_spent(api, password):
    # End to end through the HTTP layer, with the real Lua script and a real
    # Redis: the limit is 10/minute and every request here shares one IP.
    api.post(
        "/api/v1/auth/register",
        json={"email": "throttled@example.com", "password": password},
    )

    statuses = [
        api.post(
            "/api/v1/auth/login",
            json={"email": "throttled@example.com", "password": "wrong-password"},
        ).status_code
        for _ in range(12)
    ]

    # Brute-force attempts stop being answered at all, which is the point:
    # each one costs us an argon2 verification otherwise.
    assert 429 in statuses
    assert statuses[-1] == 429
