"""Authentication endpoints.

The refresh token never appears in a response body — it is set as an
httpOnly cookie scoped to this router's prefix, so JavaScript cannot read it
and it is not sent with requests to any other path (ADR-008).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Cookie, Depends, Response, status
from pydantic import BaseModel, EmailStr, Field

from app.api.dependencies.auth import AuthServiceDep, CurrentUser, SettingsDep
from app.api.dependencies.rate_limit import rate_limit
from app.application.auth import IssuedTokens
from app.domain.errors import AuthenticationError

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

REFRESH_COOKIE_NAME = "refresh_token"
# Scoped to this router: the browser will not attach the refresh cookie to
# /api/v1/projects or anything else, so it is only ever exposed on the two
# endpoints that need it.
REFRESH_COOKIE_PATH = "/api/v1/auth"


class RegisterRequest(BaseModel):
    email: EmailStr
    # 12 chars minimum, no composition rules: length dominates, and rules
    # push people towards predictable substitutions. Capped because argon2
    # cost scales with input and an unbounded password is a cheap DoS.
    password: str = Field(min_length=12, max_length=1024)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(max_length=1024)


class UserResponse(BaseModel):
    id: UUID
    email: str
    role: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth token type, not a secret
    expires_in: int


def _set_refresh_cookie(response: Response, tokens: IssuedTokens, *, secure: bool) -> None:
    response.set_cookie(
        REFRESH_COOKIE_NAME,
        tokens.refresh_token,
        httponly=True,
        # Off only for local http development; on everywhere else, or the
        # cookie travels in clear text.
        secure=secure,
        # Lax, not None: the refresh endpoint is state-changing, and Lax
        # stops a cross-site page from silently triggering a refresh.
        samesite="lax",
        path=REFRESH_COOKIE_PATH,
        # max_age is a lifetime in seconds, not an absolute time. Passing an
        # epoch timestamp here would hand out a cookie valid for ~57 years.
        max_age=max(0, int((tokens.refresh_expires_at - datetime.now(UTC)).total_seconds())),
    )


# Auth endpoints fail CLOSED when Redis is unavailable (hld.md §6): without a
# working limiter there is no ceiling on credential stuffing, and argon2 makes
# each attempt expensive for us too.
_auth_rate_limit = Depends(rate_limit(bucket="auth", fail_closed=True))


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=UserResponse,
    dependencies=[_auth_rate_limit],
)
def register(payload: RegisterRequest, service: AuthServiceDep) -> UserResponse:
    user = service.register(email=str(payload.email), password=payload.password)
    return UserResponse(id=user.id, email=user.email, role=user.role)


@router.post("/login", response_model=TokenResponse, dependencies=[_auth_rate_limit])
def login(
    payload: LoginRequest,
    response: Response,
    service: AuthServiceDep,
    settings: SettingsDep,
) -> TokenResponse:
    _, tokens = service.login(email=str(payload.email), password=payload.password)
    _set_refresh_cookie(response, tokens, secure=settings.environment != "local")
    return TokenResponse(access_token=tokens.access_token, expires_in=tokens.access_expires_in)


@router.post("/refresh", response_model=TokenResponse, dependencies=[_auth_rate_limit])
def refresh(
    response: Response,
    service: AuthServiceDep,
    settings: SettingsDep,
    refresh_token: Annotated[str | None, Cookie(alias=REFRESH_COOKIE_NAME)] = None,
) -> TokenResponse:
    if refresh_token is None:
        raise AuthenticationError("invalid credentials")

    tokens = service.refresh(presented_token=refresh_token)
    _set_refresh_cookie(response, tokens, secure=settings.environment != "local")
    return TokenResponse(access_token=tokens.access_token, expires_in=tokens.access_expires_in)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    response: Response,
    service: AuthServiceDep,
    refresh_token: Annotated[str | None, Cookie(alias=REFRESH_COOKIE_NAME)] = None,
) -> None:
    # Idempotent and always 204: whether that token existed is not something
    # an unauthenticated caller gets to learn.
    if refresh_token is not None:
        service.logout(presented_token=refresh_token)
    response.delete_cookie(REFRESH_COOKIE_NAME, path=REFRESH_COOKIE_PATH)


@router.get("/me", response_model=UserResponse)
def me(user: CurrentUser) -> UserResponse:
    return UserResponse(id=user.id, email=user.email, role=user.role)
