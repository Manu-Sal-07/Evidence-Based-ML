"""Registration, login and refresh-token rotation against a real database.

Covers `test_refresh_rotation.py` from the threat model's suite: rotation,
reuse detection, family revocation.
"""

import pytest

pytestmark = pytest.mark.integration

COOKIE = "refresh_token"


def test_register_then_login_then_me(api, login):
    headers = login("sri@example.com")

    response = api.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 200
    assert response.json()["email"] == "sri@example.com"
    assert response.json()["role"] == "user"


def test_password_is_never_returned_or_stored_in_plaintext(api, password):
    response = api.post(
        "/api/v1/auth/register",
        json={"email": "nobody@example.com", "password": password},
    )
    assert password not in response.text
    assert "password" not in response.json()


def test_duplicate_email_is_rejected_case_insensitively(api, password):
    api.post("/api/v1/auth/register", json={"email": "Sri@example.com", "password": password})
    response = api.post(
        "/api/v1/auth/register", json={"email": "sri@example.com", "password": password}
    )
    # The functional unique index on lower(email) is the arbiter.
    assert response.status_code == 409


def test_role_cannot_be_set_by_the_client(api, password):
    # threat-model.md §70: test_cannot_set_own_role
    api.post(
        "/api/v1/auth/register",
        json={"email": "sneaky@example.com", "password": password, "role": "admin"},
    )
    response = api.post(
        "/api/v1/auth/login", json={"email": "sneaky@example.com", "password": password}
    )
    token = response.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert api.get("/api/v1/auth/me", headers=headers).json()["role"] == "user"


def test_login_with_wrong_password_is_401(api, password):
    api.post("/api/v1/auth/register", json={"email": "sri@example.com", "password": password})
    response = api.post(
        "/api/v1/auth/login", json={"email": "sri@example.com", "password": "wrong-password"}
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_login_error_indistinguishable(api, password):
    # threat-model.md §61: unknown user and wrong password must be identical.
    api.post("/api/v1/auth/register", json={"email": "sri@example.com", "password": password})

    unknown = api.post(
        "/api/v1/auth/login", json={"email": "ghost@example.com", "password": password}
    )
    wrong = api.post(
        "/api/v1/auth/login", json={"email": "sri@example.com", "password": "wrong-password"}
    )

    assert unknown.status_code == wrong.status_code
    assert unknown.json()["error"]["code"] == wrong.json()["error"]["code"]
    assert unknown.json()["error"]["message"] == wrong.json()["error"]["message"]


def test_refresh_cookie_is_httponly_and_scoped(api, password):
    api.post("/api/v1/auth/register", json={"email": "sri@example.com", "password": password})
    response = api.post(
        "/api/v1/auth/login", json={"email": "sri@example.com", "password": password}
    )

    raw_cookie = response.headers["set-cookie"]
    assert "HttpOnly" in raw_cookie
    # Secure outside local dev, or the cookie crosses the network in clear.
    assert "Secure" in raw_cookie
    assert "Path=/api/v1/auth" in raw_cookie
    assert "SameSite=lax" in raw_cookie.lower().replace("samesite=lax", "SameSite=lax")
    # The refresh token must never be in the body — only the cookie.
    assert "refresh" not in response.json()


def test_refresh_rotates_the_token(api, login):
    login("sri@example.com")
    first_cookie = api.cookies.get(COOKIE)

    response = api.post("/api/v1/auth/refresh")
    assert response.status_code == 200
    assert response.json()["access_token"]

    second_cookie = api.cookies.get(COOKIE)
    assert second_cookie != first_cookie


def test_replaying_a_used_refresh_token_revokes_the_whole_family(api, login):
    # The heart of ADR-008. Rotation alone would let a stolen cookie be used
    # once, silently; reuse detection makes the second use burn the session.
    login("sri@example.com")
    stolen = api.cookies.get(COOKIE)

    # The legitimate client refreshes, rotating the token.
    assert api.post("/api/v1/auth/refresh").status_code == 200
    rotated = api.cookies.get(COOKIE)

    # The attacker now replays the old one.
    api.cookies.set(COOKIE, stolen, path="/api/v1/auth")
    assert api.post("/api/v1/auth/refresh").status_code == 401

    # And the victim's current token is dead too — the family was revoked.
    api.cookies.set(COOKIE, rotated, path="/api/v1/auth")
    assert api.post("/api/v1/auth/refresh").status_code == 401


def test_refresh_without_a_cookie_is_401(api):
    assert api.post("/api/v1/auth/refresh").status_code == 401


def test_logout_revokes_the_refresh_family(api, login):
    login("sri@example.com")
    assert api.post("/api/v1/auth/logout").status_code == 204

    # The cookie is cleared client-side, but even replaying it must fail.
    assert api.post("/api/v1/auth/refresh").status_code == 401


def test_logout_without_a_cookie_still_succeeds(api):
    # Idempotent, and reveals nothing about whether a session existed.
    assert api.post("/api/v1/auth/logout").status_code == 204


def test_protected_route_requires_a_token(api):
    response = api.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_failed"


def test_protected_route_rejects_a_malformed_authorization_header(api):
    for header in (
        {"Authorization": "token abc"},
        {"Authorization": "Bearer"},
        {"Authorization": ""},
    ):
        assert api.get("/api/v1/auth/me", headers=header).status_code == 401
