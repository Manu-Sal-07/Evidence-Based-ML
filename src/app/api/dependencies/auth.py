"""Request-scoped wiring for identity and the services that need it.

This module is where the infrastructure adapters are injected into the
application services — `api/` is the only layer allowed to know about both.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.application.auth import AuthService, TokenPolicy
from app.application.datasets import DatasetService
from app.application.plans import PlanService
from app.application.profiling import ProfileReadService
from app.application.projects import ProjectService
from app.config import Settings
from app.domain.entities import User
from app.domain.errors import AuthenticationError
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyExecutionRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyJobRepository,
    SqlAlchemyPlanRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyProjectRepository,
    SqlAlchemyRefreshTokenRepository,
    SqlAlchemyUnitOfWork,
    SqlAlchemyUserRepository,
)
from app.security.tokens import verify_access_token

BEARER_PREFIX = "Bearer "


def get_settings_from_app(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_session(request: Request) -> Iterator[Session]:
    """One session per request, always closed.

    Rollback on the way out is a safety net, not the commit path: services
    commit explicitly through the unit of work. Anything still uncommitted
    when the request ends was not meant to be written.
    """
    session_factory = request.app.state.session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings_from_app)]


def get_auth_service(session: SessionDep, settings: SettingsDep) -> AuthService:
    return AuthService(
        users=SqlAlchemyUserRepository(session),
        refresh_tokens=SqlAlchemyRefreshTokenRepository(session),
        uow=SqlAlchemyUnitOfWork(session),
        policy=TokenPolicy(
            secret=settings.jwt_secret,
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            access_ttl_seconds=settings.access_token_ttl_seconds,
            refresh_ttl_seconds=settings.refresh_token_ttl_seconds,
        ),
    )


def get_dataset_service(request: Request, session: SessionDep) -> DatasetService:
    settings: Settings = request.app.state.settings
    return DatasetService(
        datasets=SqlAlchemyDatasetRepository(session),
        projects=SqlAlchemyProjectRepository(session),
        object_store=request.app.state.object_store,
        uow=SqlAlchemyUnitOfWork(session),
        max_upload_bytes=settings.max_upload_bytes,
        # The same session, so the profiling job is enqueued inside the same
        # transaction as the dataset and its version — `hld.md` §4.1's outbox.
        # A separate session here would recreate exactly the dual-write
        # problem ADR-004 chose a Postgres queue to avoid.
        jobs=SqlAlchemyJobRepository(session),
    )


def get_plan_service(session: SessionDep) -> PlanService:
    """Wired **without** a planner, deliberately.

    `PlanService.generate_plans` calls an LLM twice and validates against a
    full profile — expensive work, which CLAUDE.md §6 forbids inside a request.
    Leaving `planner=None` here means no HTTP route can start a planning run
    even by accident; the attempt raises instead. Week 7's graph and week 8's
    worker construct the service *with* a planner, because they are allowed to.
    """
    return PlanService(
        investigations=SqlAlchemyInvestigationRepository(session),
        plans=SqlAlchemyPlanRepository(session),
        datasets=SqlAlchemyDatasetRepository(session),
        profiles=SqlAlchemyProfileRepository(session),
        projects=SqlAlchemyProjectRepository(session),
        executions=SqlAlchemyExecutionRepository(session),
        jobs=SqlAlchemyJobRepository(session),
        uow=SqlAlchemyUnitOfWork(session),
    )


def get_profile_read_service(session: SessionDep) -> ProfileReadService:
    """Reads only.

    There is deliberately no `get_profiling_service` here. Profiling is
    minutes of CPU on a 100 MB parse, and CLAUDE.md §6 forbids that inside an
    HTTP request — so no dependency exists that would let a route start one
    by accident. The write path is reachable from the worker (week 8) and
    from `scripts/profile_dataset_version.py`, and from nowhere else.
    """
    return ProfileReadService(
        datasets=SqlAlchemyDatasetRepository(session),
        projects=SqlAlchemyProjectRepository(session),
        profiles=SqlAlchemyProfileRepository(session),
    )


def get_project_service(session: SessionDep) -> ProjectService:
    return ProjectService(
        projects=SqlAlchemyProjectRepository(session),
        uow=SqlAlchemyUnitOfWork(session),
    )


def get_current_user(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
) -> User:
    """Verify the bearer token, then load the user from the database.

    The token proves *identity only* — it deliberately carries no role or
    is_active claim. Reading those from the database on every request costs
    one indexed primary-key lookup and buys immediate revocation: a
    deactivated user loses access on their next request rather than whenever
    their 15-minute token happens to expire.
    """
    header = request.headers.get("Authorization", "")
    if not header.startswith(BEARER_PREFIX):
        raise AuthenticationError("invalid credentials")

    claims = verify_access_token(
        header[len(BEARER_PREFIX) :],
        secret=settings.jwt_secret,
        issuer=settings.jwt_issuer,
        audience=settings.jwt_audience,
    )

    user = SqlAlchemyUserRepository(session).get_by_id(claims.user_id)
    if user is None or not user.is_active:
        # Same error as a bad token: whether the subject still exists is not
        # the caller's business.
        raise AuthenticationError("invalid credentials")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
ProjectServiceDep = Annotated[ProjectService, Depends(get_project_service)]
DatasetServiceDep = Annotated[DatasetService, Depends(get_dataset_service)]
ProfileReadServiceDep = Annotated[ProfileReadService, Depends(get_profile_read_service)]
PlanServiceDep = Annotated[PlanService, Depends(get_plan_service)]
