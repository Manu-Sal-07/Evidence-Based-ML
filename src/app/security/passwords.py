"""Password hashing with argon2id.

argon2id rather than bcrypt (ADR-008): it is *memory*-hard, not just
CPU-hard, which is what makes GPU and ASIC cracking expensive rather than
merely slow. bcrypt's small fixed memory footprint is exactly what parallel
hardware likes.

The library handles the parts that are easy to get wrong by hand: a random
per-password salt, constant-time comparison, and encoding the parameters into
the hash string so they can be raised later without invalidating existing
hashes.
"""

from __future__ import annotations

import contextlib

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_hasher = PasswordHasher()

# Verifying against a real hash of a throwaway password, used when no user
# matched. Without it, "unknown email" returns in microseconds while "wrong
# password" takes the full argon2 work factor — a timing oracle that turns
# the login endpoint into a user-enumeration endpoint. See the threat model's
# `test_login_error_indistinguishable`.
_DUMMY_HASH = _hasher.hash("dummy-password-for-constant-time-login")


def hash_password(plain_password: str) -> str:
    return _hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """False on any failure — never raises for a bad password or a bad hash.

    A stored hash that is corrupt or in an unrecognised format is a failed
    verification, not a 500: it must not be distinguishable from a wrong
    password by the caller.
    """
    try:
        return _hasher.verify(password_hash, plain_password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password() -> None:
    """Burn the same work factor as a real verification.

    Call on the no-such-user path so both outcomes cost the same.
    """
    with contextlib.suppress(VerifyMismatchError, VerificationError, InvalidHashError):
        _hasher.verify(_DUMMY_HASH, "not-the-dummy-password")


def needs_rehash(password_hash: str) -> bool:
    """True when a hash was made with weaker parameters than current policy.

    Raising the work factor is worthless if existing users keep their old
    hashes forever; the upgrade happens on next successful login, which is
    the only moment the plaintext is available.
    """
    try:
        return _hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return True
