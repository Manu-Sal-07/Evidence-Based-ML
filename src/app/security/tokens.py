"""Access tokens (JWT) and refresh tokens (opaque).

Two different mechanisms on purpose (ADR-008):

- **Access token** — a signed JWT, ~15 minutes, held in JS memory. Self-
  contained so it can be verified without a lookup; the price is that it
  cannot be revoked before it expires, which is why the window is short.
- **Refresh token** — not a JWT. A high-entropy random string that means
  nothing on its own; its authority comes entirely from a row in the
  database, so it *can* be revoked instantly. Only ever stored SHA-256
  hashed: a database dump must not be a set of working credentials.

HS256 rather than RS256: one process mints and the same process verifies, so
asymmetric keys buy nothing here. What matters far more is that the decode
call pins the algorithm — see `verify_access_token`.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt

from app.domain.errors import AuthenticationError

# A list of exactly one. PyJWT requires `algorithms` explicitly, and this is
# the defence against both `alg: none` and algorithm confusion (a token
# claiming RS256 being verified with the HMAC secret as if it were a public
# key). Never widen this to accept whatever the token asks for — the token is
# attacker-controlled input, including its header.
_ALLOWED_ALGORITHMS = ["HS256"]
_ALGORITHM = "HS256"

REFRESH_TOKEN_BYTES = 32


@dataclass(frozen=True)
class AccessTokenClaims:
    user_id: UUID
    expires_at: datetime


def mint_access_token(
    *,
    user_id: UUID,
    secret: str,
    issuer: str,
    audience: str,
    ttl_seconds: int,
    now: datetime | None = None,
) -> str:
    issued_at = now or datetime.now(UTC)
    expires_at = issued_at + timedelta(seconds=ttl_seconds)
    payload = {
        "sub": str(user_id),
        "iss": issuer,
        "aud": audience,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    # Deliberately no role or is_active claim: authorization state is read
    # from the database on each request, so a deactivated user loses access
    # immediately rather than at the end of this token's lifetime.
    return jwt.encode(payload, secret, algorithm=_ALGORITHM)


def verify_access_token(
    token: str,
    *,
    secret: str,
    issuer: str,
    audience: str,
) -> AccessTokenClaims:
    """Raise `AuthenticationError` on anything that isn't a valid token.

    Every failure mode collapses to one error with no detail, so a caller
    cannot learn whether a token was expired, forged, or for another
    audience.
    """
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=_ALLOWED_ALGORITHMS,
            issuer=issuer,
            audience=audience,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthenticationError("invalid or expired token") from exc

    try:
        user_id = UUID(payload["sub"])
    except (KeyError, ValueError) as exc:
        raise AuthenticationError("invalid or expired token") from exc

    return AccessTokenClaims(
        user_id=user_id,
        expires_at=datetime.fromtimestamp(payload["exp"], tz=UTC),
    )


def generate_refresh_token() -> str:
    """A high-entropy opaque token. 256 bits — not guessable, ever."""
    return secrets.token_urlsafe(REFRESH_TOKEN_BYTES)


def hash_refresh_token(token: str) -> bytes:
    """SHA-256, not argon2.

    Deliberately different from password hashing: this input is 256 bits of
    machine-generated entropy, so there is no dictionary to attack and no
    reason to pay a memory-hard work factor on every refresh. Passwords are
    low-entropy and human-chosen, which is what argon2id exists for.
    """
    return hashlib.sha256(token.encode()).digest()
