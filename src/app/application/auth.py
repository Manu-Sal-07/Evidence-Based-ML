"""Registration, login, refresh rotation and logout.

Depends only on domain ports and the security primitives, never on
SQLAlchemy or FastAPI — so every rule below is testable with in-memory fakes
and no database.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from app.application.audit import AuditTrail
from app.domain.entities import RefreshToken, User
from app.domain.errors import AuthenticationError
from app.domain.ids import new_id
from app.domain.repositories import RefreshTokenRepository, UnitOfWork, UserRepository
from app.security.passwords import hash_password, verify_dummy_password, verify_password
from app.security.tokens import (
    generate_refresh_token,
    hash_refresh_token,
    mint_access_token,
)

# One message for every authentication failure. Distinguishing "no such
# user" from "wrong password" from "replayed token" hands an attacker a free
# oracle; the specific cause goes to the log instead.
_GENERIC_AUTH_FAILURE = "invalid credentials"


@dataclass(frozen=True)
class TokenPolicy:
    secret: str
    issuer: str
    audience: str
    access_ttl_seconds: int
    refresh_ttl_seconds: int


@dataclass(frozen=True)
class IssuedTokens:
    access_token: str
    refresh_token: str
    access_expires_in: int
    refresh_expires_at: datetime


class AuthService:
    def __init__(
        self,
        *,
        users: UserRepository,
        refresh_tokens: RefreshTokenRepository,
        uow: UnitOfWork,
        policy: TokenPolicy,
        audit: AuditTrail,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._audit = audit
        self._users = users
        self._refresh_tokens = refresh_tokens
        self._uow = uow
        self._policy = policy
        self._now = clock or (lambda: datetime.now(UTC))

    # --- registration ----------------------------------------------------

    def register(self, *, email: str, password: str) -> User:
        """Insert and let the unique index arbitrate.

        No "does this email exist?" check first: that is a TOCTOU race two
        concurrent registrations will lose. A duplicate surfaces as a
        `ConflictError` from the unit of work.

        The role is hard-coded rather than taken from input — the threat
        model's `test_cannot_set_own_role`.
        """
        user = User(
            id=new_id(),
            email=email.strip(),
            password_hash=hash_password(password),
            role="user",
            is_active=True,
        )
        self._users.add(user)
        self._audit.record(
            "auth.register", resource_type="user", actor_user_id=user.id, resource_id=user.id
        )
        self._uow.commit()
        return user

    # --- login -----------------------------------------------------------

    def login(self, *, email: str, password: str) -> tuple[User, IssuedTokens]:
        user = self._users.get_by_email(email)

        if user is None:
            # Burn the same argon2 work factor as a real verification would,
            # so response time does not reveal whether the account exists.
            verify_dummy_password()
            self._deny_login(None, reason="unknown_account")
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        if not verify_password(password, user.password_hash):
            self._deny_login(user.id, reason="wrong_password")
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        # Checked here *and* on every authenticated request, since an access
        # token minted before deactivation would otherwise stay valid.
        if not user.is_active:
            self._deny_login(user.id, reason="inactive")
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        tokens, _ = self._issue_tokens(user_id=user.id, family_id=new_id())
        self._audit.record(
            "auth.login", resource_type="user", actor_user_id=user.id, resource_id=user.id
        )
        self._uow.commit()
        return user, tokens

    # --- refresh ---------------------------------------------------------

    def refresh(self, *, presented_token: str) -> IssuedTokens:
        """Rotate the refresh token, or detect replay and burn the family.

        Rotation without reuse detection is theatre: an attacker who steals a
        cookie simply refreshes before the victim does, and nothing ever
        notices. Here, the *second* use of any token — whether by the victim
        or the thief, which is unknowable — revokes the whole login session.
        """
        token_hash = hash_refresh_token(presented_token)
        stored = self._refresh_tokens.get_by_hash(token_hash)

        if stored is None:
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        if stored.used_at is not None:
            # Replay. The revocation must survive the failed request, so it
            # is committed before the error is raised — this is the reason
            # UnitOfWork is a port at all.
            #
            # The audit row rides in the same commit. A replay is the one
            # authentication failure that is evidence of theft rather than of
            # a typo, so it is recorded against the account it hit. No actor:
            # which of the two holders presented the token is unknowable,
            # which is the whole reason the family is burned.
            self._refresh_tokens.revoke_family(stored.family_id)
            self._audit.record(
                "auth.refresh_reuse_detected",
                resource_type="user",
                actor_user_id=None,
                resource_id=stored.user_id,
                details={"family_id": str(stored.family_id)},
            )
            self._uow.commit()
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        if not stored.is_usable(now=self._now()):
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        user = self._users.get_by_id(stored.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError(_GENERIC_AUTH_FAILURE)

        # New token stays in the same family, so the chain remains revocable
        # as one unit.
        issued, new_token_id = self._issue_tokens(user_id=user.id, family_id=stored.family_id)
        self._refresh_tokens.mark_used(stored.id, replaced_by=new_token_id)
        self._uow.commit()
        return issued

    # --- logout ----------------------------------------------------------

    def logout(self, *, presented_token: str) -> None:
        """Revoke the whole family, and never reveal whether it existed.

        Cannot un-mint the current access token — that stays valid until it
        expires, which is precisely why the access TTL is short (ADR-008).
        """
        stored = self._refresh_tokens.get_by_hash(hash_refresh_token(presented_token))
        if stored is not None:
            self._refresh_tokens.revoke_family(stored.family_id)
            self._uow.commit()

    # --- internals -------------------------------------------------------

    def _deny_login(self, user_id: UUID | None, *, reason: str) -> None:
        """Record a failed login against the account it targeted.

        `resource_id`, not `actor_user_id`: whoever typed the wrong password
        has not proven they are this user — that is what just failed — so
        naming them as the actor would put an unverified identity in the one
        table meant to be trustworthy about who did what.

        **Every failure path writes a row, including an unknown email.** The
        first version skipped that one, and the wrong-password path then paid
        for a commit the unknown-email path did not: a systematic difference
        in response time that `verify_dummy_password` exists to remove. Small
        next to argon2's cost, but a timing oracle does not need to be large,
        only consistent — and averaging enough requests makes it so.

        The unknown-email row stores no email. It is user-supplied text that
        is sometimes a password typed into the wrong field, and the count of
        such rows is the credential-stuffing signal anyway. The reason goes
        here, never in the response: the client still gets one generic
        message, so the audit table is not an oracle.
        """
        self._audit.deny(
            "auth.login",
            resource_type="user",
            actor_user_id=None,
            resource_id=user_id,
            details={"reason": reason},
        )

    def _issue_tokens(self, *, user_id: UUID, family_id: UUID) -> tuple[IssuedTokens, UUID]:
        """Returns the tokens and the id of the refresh row just created."""
        now = self._now()
        raw_refresh = generate_refresh_token()
        refresh_expires_at = now + timedelta(seconds=self._policy.refresh_ttl_seconds)

        token_id = new_id()
        self._refresh_tokens.add(
            RefreshToken(
                id=token_id,
                user_id=user_id,
                family_id=family_id,
                token_hash=hash_refresh_token(raw_refresh),
                expires_at=refresh_expires_at,
            )
        )

        access_token = mint_access_token(
            user_id=user_id,
            secret=self._policy.secret,
            issuer=self._policy.issuer,
            audience=self._policy.audience,
            ttl_seconds=self._policy.access_ttl_seconds,
            now=now,
        )
        return (
            IssuedTokens(
                access_token=access_token,
                refresh_token=raw_refresh,
                access_expires_in=self._policy.access_ttl_seconds,
                refresh_expires_at=refresh_expires_at,
            ),
            token_id,
        )
