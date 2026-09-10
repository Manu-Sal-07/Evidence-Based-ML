"""Access-token verification under attack.

Named in `docs/security/threat-model.md` §59: `test_forged_token_rejected`,
`test_alg_none_rejected`. Every mitigation in that table names its test, and
this is that file.
"""

import base64
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from app.domain.errors import AuthenticationError
from app.security.tokens import (
    generate_refresh_token,
    hash_refresh_token,
    mint_access_token,
    verify_access_token,
)

pytestmark = pytest.mark.security

SECRET = "test-secret-that-is-at-least-32-characters-long"
OTHER_SECRET = "a-completely-different-secret-also-32-chars-long"
ISSUER = "evidence-driven-ml"
AUDIENCE = "evidence-driven-ml-api"


def _verify(token: str):
    return verify_access_token(token, secret=SECRET, issuer=ISSUER, audience=AUDIENCE)


def _mint(**overrides) -> str:
    kwargs = {
        "user_id": uuid4(),
        "secret": SECRET,
        "issuer": ISSUER,
        "audience": AUDIENCE,
        "ttl_seconds": 900,
    }
    kwargs.update(overrides)
    return mint_access_token(**kwargs)


def _unsigned_token(payload: dict) -> str:
    def segment(data: dict) -> str:
        raw = json.dumps(data, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{segment({'alg': 'none', 'typ': 'JWT'})}.{segment(payload)}."


def _valid_payload() -> dict:
    now = datetime.now(UTC)
    return {
        "sub": str(uuid4()),
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=15)).timestamp()),
    }


def test_a_freshly_minted_token_verifies():
    user_id = uuid4()
    claims = _verify(_mint(user_id=user_id))
    assert claims.user_id == user_id


def test_forged_token_rejected():
    # Signed with a secret we do not hold: the signature must not check out.
    forged = jwt.encode(_valid_payload(), OTHER_SECRET, algorithm="HS256")
    with pytest.raises(AuthenticationError):
        _verify(forged)


def test_alg_none_rejected():
    # The classic attack: strip the signature and declare the token unsigned.
    # Rejected because decode pins algorithms=["HS256"].
    with pytest.raises(AuthenticationError):
        _verify(_unsigned_token(_valid_payload()))


def test_signature_stripped_rejected():
    header, payload, _ = _mint().split(".")
    with pytest.raises(AuthenticationError):
        _verify(f"{header}.{payload}.")


def test_algorithm_not_on_the_allow_list_rejected():
    # Correct secret, valid signature — but HS512 is not what we pin.
    # Accepting whatever the header asks for is how confusion attacks work.
    token = jwt.encode(_valid_payload(), SECRET, algorithm="HS512")
    with pytest.raises(AuthenticationError):
        _verify(token)


def test_expired_token_rejected():
    with pytest.raises(AuthenticationError):
        _verify(_mint(now=datetime.now(UTC) - timedelta(hours=2), ttl_seconds=60))


def test_token_for_another_audience_rejected():
    with pytest.raises(AuthenticationError):
        _verify(_mint(audience="some-other-service"))


def test_token_from_another_issuer_rejected():
    with pytest.raises(AuthenticationError):
        _verify(_mint(issuer="some-other-issuer"))


def test_token_missing_required_claims_rejected():
    payload = _valid_payload()
    del payload["exp"]
    with pytest.raises(AuthenticationError):
        _verify(jwt.encode(payload, SECRET, algorithm="HS256"))


def test_token_with_unparseable_subject_rejected():
    payload = _valid_payload()
    payload["sub"] = "not-a-uuid"
    with pytest.raises(AuthenticationError):
        _verify(jwt.encode(payload, SECRET, algorithm="HS256"))


def test_garbage_is_rejected_without_crashing():
    for junk in ("", "...", "not.a.token", "a.b.c.d"):
        with pytest.raises(AuthenticationError):
            _verify(junk)


def test_failure_messages_reveal_nothing_about_the_cause():
    # An attacker must not be able to tell "expired" from "forged" from
    # "wrong audience" — that difference is a free oracle.
    messages = set()
    for token in (
        jwt.encode(_valid_payload(), OTHER_SECRET, algorithm="HS256"),
        _mint(now=datetime.now(UTC) - timedelta(hours=2), ttl_seconds=60),
        _mint(audience="some-other-service"),
    ):
        with pytest.raises(AuthenticationError) as caught:
            _verify(token)
        messages.add(caught.value.message)

    assert len(messages) == 1


def test_refresh_tokens_are_unguessable_and_unique():
    tokens = {generate_refresh_token() for _ in range(1000)}
    assert len(tokens) == 1000
    # 32 bytes base64url-encoded, so comfortably above any brute-force reach.
    assert all(len(token) >= 40 for token in tokens)


def test_refresh_token_hash_is_deterministic_and_irreversible():
    token = generate_refresh_token()
    assert hash_refresh_token(token) == hash_refresh_token(token)
    assert hash_refresh_token(token) != hash_refresh_token(generate_refresh_token())
    # 32 raw bytes of SHA-256, and the token itself must not be recoverable
    # from what we store.
    assert len(hash_refresh_token(token)) == 32
    assert token.encode() not in hash_refresh_token(token)
