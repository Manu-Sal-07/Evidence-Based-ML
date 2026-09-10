"""Redis fixed-window rate limiting.

Two things this has to get right.

**Atomicity.** `INCR` then `EXPIRE` is two round-trips, and a process that
dies between them leaves a key with no TTL — a counter that never resets,
which locks the caller out permanently. Doing both inside a Lua script makes
them one atomic operation, because Redis runs a script to completion without
interleaving other commands. `SET NX` + `INCR` has the same problem in a
different shape; the script is the honest fix.

**Behaviour when Redis is gone.** Deliberately not uniform — `hld.md` §6
splits it by endpoint class. Auth and expensive endpoints **fail closed**:
without a working limiter there is no way to know a caller is within budget,
and letting everything through hands an attacker unlimited credential-stuffing
attempts for the length of the outage. Reads **fail open with a logged
alarm**, because nobody brute-forces a read of their own data and Redis is
explicitly allowed to be lossy (ADR-004).

Known limitation, stated rather than hidden: a fixed window permits a burst
of up to 2x the limit across a window boundary (N at 0:59, N more at 1:00).
A sliding-window log fixes that at the cost of storing every request
timestamp. At a 10/minute auth limit that burst is not the threat model's
concern; if it ever becomes one, the fix is a change inside this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import redis
from redis.exceptions import RedisError

from app.domain.errors import ServiceUnavailableError
from app.infrastructure.logging import get_logger

_log = get_logger("app.infrastructure.rate_limiter")

# KEYS[1] = counter key, ARGV[1] = window seconds.
# The TTL is set only on the first increment of a window, so a burst of
# requests inside one window cannot keep pushing the expiry outwards.
_FIXED_WINDOW_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return current
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    current: int
    limit: int


class RateLimiter:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client
        self._script = client.register_script(_FIXED_WINDOW_SCRIPT)

    def check(
        self, *, key: str, limit: int, window_seconds: int, fail_closed: bool
    ) -> RateLimitDecision:
        """Count this request and say whether it is within budget.

        `fail_closed` decides what happens when Redis itself is unreachable,
        and is a property of the endpoint class rather than a global setting.
        """
        try:
            current = int(self._script(keys=[key], args=[window_seconds]))
        except RedisError as exc:
            if fail_closed:
                # No limiter means no protection; refuse rather than serve an
                # endpoint whose only brute-force defence just disappeared.
                _log.error("rate_limiter.unavailable_failing_closed", key=key)
                raise ServiceUnavailableError(
                    "rate limiting is unavailable; please retry shortly"
                ) from exc
            # Loud, not silent: availability is preserved, but an operator
            # still has to find out.
            _log.error("rate_limiter.unavailable_failing_open", key=key)
            return RateLimitDecision(allowed=True, current=0, limit=limit)

        return RateLimitDecision(allowed=current <= limit, current=current, limit=limit)


def create_redis_client(redis_url: str) -> redis.Redis:
    return redis.Redis.from_url(
        redis_url,
        # Bounded, and short: a hanging Redis must not hold a threadpool
        # thread — the same lesson as the Postgres connect_timeout in week 1.
        socket_connect_timeout=2,
        socket_timeout=2,
        decode_responses=False,
    )
