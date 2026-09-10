"""`_env_file=None` on every construction: these tests must not read the
developer's real .env, or they'd pass or fail depending on whose machine
they run on.
"""

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings

VALID_JWT_SECRET = "unit-test-signing-key-that-is-at-least-32-chars"


def _settings(**overrides):
    overrides.setdefault("jwt_secret", VALID_JWT_SECRET)
    overrides.setdefault("s3_access_key", "test-key")
    overrides.setdefault("s3_secret_key", "test-secret")
    return Settings(_env_file=None, **overrides)


def test_database_url_is_required(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        _settings()


def test_jwt_secret_is_required(monkeypatch):
    # No fallback signing key: a process without one must refuse to start
    # rather than share a publicly-known secret with every other deployment.
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            database_url="postgresql://x/y",
            s3_access_key="k",
            s3_secret_key="s",
        )


def test_short_jwt_secret_is_rejected():
    with pytest.raises(ValidationError):
        _settings(database_url="postgresql://x/y", jwt_secret="too-short")


def test_bare_postgresql_url_is_normalised_to_psycopg():
    settings = _settings(database_url="postgresql://user:pw@localhost:5432/db")
    assert settings.database_url == "postgresql+psycopg://user:pw@localhost:5432/db"


def test_explicit_psycopg_url_is_left_alone():
    url = "postgresql+psycopg://user:pw@localhost:5432/db"
    assert _settings(database_url=url).database_url == url


def test_non_postgres_url_is_rejected():
    with pytest.raises(ValidationError, match="postgresql"):
        _settings(database_url="sqlite:///./test.db")


def test_url_without_a_scheme_is_rejected():
    with pytest.raises(ValidationError, match="postgresql"):
        _settings(database_url="just-a-hostname")


def test_pool_size_must_be_at_least_one():
    with pytest.raises(ValidationError):
        _settings(database_url="postgresql://x/y", db_pool_size=0)


def test_pool_timeout_must_be_positive():
    with pytest.raises(ValidationError):
        _settings(database_url="postgresql://x/y", db_pool_timeout_seconds=0)


def test_get_settings_returns_one_cached_instance(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/db")
    monkeypatch.setenv("JWT_SECRET", VALID_JWT_SECRET)
    monkeypatch.setenv("S3_ACCESS_KEY", "test-key")
    monkeypatch.setenv("S3_SECRET_KEY", "test-secret")
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()
