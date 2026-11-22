"""Who can read the model/metric registry.

CLAUDE.md §8: a PR adding an endpoint without an authorization test does not
merge. Unlike every other resource route, there is no ownership to check
here — this is deployment-constant data, the same for every user — so the
only thing worth asserting is that it still requires authentication, and
that the shape matches `domain/model_registry.py`'s own allow-list rather
than a second, hand-maintained copy that could drift from it.
"""

from __future__ import annotations

import pytest

from app.domain.model_registry import METRIC_KEYS, MODEL_KEYS

pytestmark = [pytest.mark.security, pytest.mark.integration]


def test_requires_authentication(api) -> None:
    assert api.get("/api/v1/model-registry").status_code == 401


def test_returns_the_real_allow_list(api, login) -> None:
    headers = login("registry-reader@example.com")

    response = api.get("/api/v1/model-registry", headers=headers)

    assert response.status_code == 200
    body = response.json()
    assert {m["key"] for m in body["models"]} == set(MODEL_KEYS)
    assert {m["key"] for m in body["metrics"]} == set(METRIC_KEYS)
    # Every model and metric carries a human-readable name — the whole point
    # of this route existing is that the frontend never has to show a raw
    # key like "gradient_boosting_classifier" to a person.
    assert all(m["display_name"] for m in body["models"])
    assert all(m["display_name"] for m in body["metrics"])
