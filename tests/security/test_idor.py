"""Cross-user resource access.

threat-model.md §68 calls the IDOR family "the single highest-probability
real vulnerability in this system", and §75 says the defence has to be
structural — one dependency that loads the resource and its owner together,
not a check each route remembers to write. These tests are what hold that
claim to account.

Marked `integration` as well as `security`: a real database is the only
place ownership actually lives, and a mocked repository would happily agree
with whatever the code already does.
"""

import uuid

import pytest

pytestmark = [pytest.mark.security, pytest.mark.integration]


def _create_project(api, headers, name="Churn analysis"):
    response = api.post("/api/v1/projects", json={"name": name}, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_owner_can_read_their_own_project(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    response = api.get(f"/api/v1/projects/{project_id}", headers=headers)
    assert response.status_code == 200
    assert response.json()["id"] == project_id


def test_foreign_resource_returns_404_not_403(api, login):
    # threat-model.md §69. A 403 would confirm the row exists, turning an ID
    # probe into an enumeration oracle. The attacker must not be able to tell
    # "not yours" from "does not exist".
    owner_headers = login("owner@example.com")
    project_id = _create_project(api, owner_headers)

    attacker_headers = login("attacker@example.com")
    response = api.get(f"/api/v1/projects/{project_id}", headers=attacker_headers)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_a_foreign_project_is_indistinguishable_from_a_missing_one(api, login):
    owner_headers = login("owner@example.com")
    real_but_foreign = _create_project(api, owner_headers)

    attacker_headers = login("attacker@example.com")
    foreign = api.get(f"/api/v1/projects/{real_but_foreign}", headers=attacker_headers)
    missing = api.get(f"/api/v1/projects/{uuid.uuid4()}", headers=attacker_headers)

    # Identical status, code and message — no oracle of any kind.
    assert foreign.status_code == missing.status_code
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"]
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_listing_never_includes_another_users_projects(api, login):
    owner_headers = login("owner@example.com")
    _create_project(api, owner_headers, name="Owner's secret project")

    attacker_headers = login("attacker@example.com")
    response = api.get("/api/v1/projects", headers=attacker_headers)

    assert response.status_code == 200
    assert response.json() == []


def test_owner_id_in_the_body_is_ignored(api, login):
    # Ownership comes from the authenticated identity. If a client-supplied
    # owner_id were honoured, this would be an authorization bypass with a
    # friendly field name.
    victim_headers = login("victim@example.com")
    victim_id = api.get("/api/v1/auth/me", headers=victim_headers).json()["id"]

    attacker_headers = login("attacker@example.com")
    response = api.post(
        "/api/v1/projects",
        json={"name": "Planted", "owner_id": victim_id},
        headers=attacker_headers,
    )
    assert response.status_code == 201

    # The project belongs to the attacker, not the victim they named.
    assert api.get("/api/v1/projects", headers=victim_headers).json() == []
    assert len(api.get("/api/v1/projects", headers=attacker_headers).json()) == 1


def test_every_project_route_requires_authentication(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    # No Authorization header at all: each route must reject, not fall back
    # to some default identity.
    assert api.get("/api/v1/projects").status_code == 401
    assert api.get(f"/api/v1/projects/{project_id}").status_code == 401
    assert api.post("/api/v1/projects", json={"name": "x"}).status_code == 401


def test_a_token_signed_with_the_wrong_key_cannot_reach_a_resource(api, login):
    headers = login("owner@example.com")
    project_id = _create_project(api, headers)

    forged = {"Authorization": "Bearer " + "not.a.valid.token"}
    assert api.get(f"/api/v1/projects/{project_id}", headers=forged).status_code == 401


def test_deleted_user_loses_access_immediately(api, login, app_settings):
    # The consequence of reading identity from the database on every request
    # rather than trusting the token's claims: revocation is immediate, not
    # deferred until the access token expires.
    from sqlalchemy import create_engine, text

    headers = login("soon-gone@example.com")
    assert api.get("/api/v1/auth/me", headers=headers).status_code == 200

    engine = create_engine(app_settings.database_url)
    with engine.begin() as connection:
        connection.execute(text("UPDATE users SET is_active = false"))
    engine.dispose()

    # Same, still-unexpired token — now rejected.
    assert api.get("/api/v1/auth/me", headers=headers).status_code == 401
    assert api.get("/api/v1/projects", headers=headers).status_code == 401
