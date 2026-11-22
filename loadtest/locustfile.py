"""The week-12 load test (hld.md §8: "k6 / locust against local compose").

Run against the read API — `GET /api/v1/auth/me` and `GET /api/v1/projects`
— at 10/50/100/250 concurrent users, per hld.md's own target: "Read API p95
< 200 ms". Locust over k6 for one concrete reason: this project has zero
JavaScript anywhere else in it, and a load-test script Sri cannot read
without switching languages is a script he will not maintain.

    uv run locust -f loadtest/locustfile.py --host http://localhost:8000 \
        --users 50 --spawn-rate 10 --run-time 2m --headless \
        --csv loadtest/results/u50

**Why every simulated user shares a small, fixed pool of tokens instead of
logging in itself.** `auth_rate_limit_per_minute` (default 10) is keyed by
*client IP* (`api/dependencies/rate_limit.py::_client_key`), not by user —
threat-model.md §60 is deliberate about this being tight, because argon2
makes every attempt expensive on purpose. Every simulated user in this test
runs from the same machine, so 250 users each calling `/login` would spend
the whole test tripping that limiter and measuring 429s, not the read path
this test exists to measure. A JWT is stateless and reusable by any number of
concurrent callers — nothing rate-limits an *authenticated* read — so this
file authenticates a handful of accounts once, up front, well under the
limiter's own budget, and every simulated user picks one of those tokens for
every request it makes for the rest of the run. That is what actually
isolates "how fast is the read API under load" from "does the login limiter
work", which are two different questions with two different honest answers.
"""

from __future__ import annotations

import logging
import random
import uuid
from typing import Any

import httpx
from locust import HttpUser, between, events, task

# Pre-authenticated once, at test start, and shared by every simulated user.
#
# **The budget is in requests, not accounts** — which is the bug the first
# real run of this file exposed. `auth_rate_limit_per_minute` defaults to 10
# and counts every call to a route carrying `_auth_rate_limit`, and each
# account costs *two* of them: one `/register`, one `/login`. Eight accounts
# is therefore sixteen requests against a budget of ten, and provisioning
# died half-way through with a 429 — tripping the very limiter this file's
# docstring explains how to avoid. Four accounts is eight requests, which
# fits, and four shared tokens serve the pool's actual purpose (not
# measuring a single-token path) exactly as well as eight did.
#
# Consecutive runs stay clear of each other because each run lasts longer
# than the limiter's one-minute window, so the budget has reset before the
# next run's provisioning starts.
_POOL_SIZE = 4
_tokens: list[str] = []


@events.test_start.add_listener
def _provision_accounts(environment: Any, **kwargs: Any) -> None:
    """Register and log in a small pool of accounts, and give each one a
    project — real rows for `GET /api/v1/projects` to actually return,
    rather than measuring the fast path of an empty list.

    Runs once, on a single process. This test is not distributed
    (`--processes`/`--worker`) — Locust's gevent-based `HttpUser` handles the
    250-user ceiling hld.md §8 asks for comfortably in one process, and
    distributing it would need this pool shared across worker processes,
    which a plain module-level list cannot do.
    """
    base_url = environment.host
    try:
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            for _ in range(_POOL_SIZE):
                email = f"loadtest-{uuid.uuid4().hex[:12]}@example.com"
                password = "loadtest-password-not-a-real-secret"  # noqa: S105
                register = client.post(
                    "/api/v1/auth/register", json={"email": email, "password": password}
                )
                register.raise_for_status()
                login = client.post(
                    "/api/v1/auth/login", json={"email": email, "password": password}
                )
                login.raise_for_status()
                _tokens.append(login.json()["access_token"])

                headers = {"Authorization": f"Bearer {_tokens[-1]}"}
                client.post("/api/v1/projects", json={"name": "Load test project"}, headers=headers)
    except httpx.HTTPError as exc:
        _abort(environment, f"provisioning failed after {len(_tokens)} of {_POOL_SIZE}: {exc}")
        return

    if len(_tokens) != _POOL_SIZE:
        _abort(environment, f"provisioned {len(_tokens)} of {_POOL_SIZE} accounts")


def _abort(environment: Any, reason: str) -> None:
    """Stop the run rather than measure with a half-built fixture.

    The first real run of this file did exactly that and it is the reason
    this function exists: provisioning raised a 429 half-way through, Locust
    logged the exception from the event listener and **carried on**, and the
    run produced a clean-looking summary — 181 requests, zero failures —
    from a token pool that was never fully built. Numbers from a fixture
    that partly failed are worse than no numbers, because they look real.

    The pre-existing `if not _tokens` guard could never catch that case: the
    exception left the listener before the guard was ever reached, so it only
    ever covered the one situation that could not silently mislead anyone.
    """
    logging.error("load test aborted: %s", reason)
    runner = getattr(environment, "runner", None)
    if runner is not None:
        runner.quit()


class ReadApiUser(HttpUser):
    """One simulated client of the read API.

    `wait_time` models a human pausing between actions rather than a client
    hammering the server in a tight loop — a load test with no think time
    measures a denial-of-service, not the traffic hld.md §8's targets are
    actually about.
    """

    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        # Picking which pre-issued token to wear for this simulated session,
        # not generating a secret — `secrets.choice` would buy nothing here.
        self._token = random.choice(_tokens)  # noqa: S311
        self._headers = {"Authorization": f"Bearer {self._token}"}

    @task(3)
    def list_projects(self) -> None:
        self.client.get("/api/v1/projects", headers=self._headers, name="/api/v1/projects")

    @task(1)
    def read_own_identity(self) -> None:
        self.client.get("/api/v1/auth/me", headers=self._headers, name="/api/v1/auth/me")
