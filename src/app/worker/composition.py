"""Wiring the worker.

The one place that knows how `application`, `agents` and `infrastructure` fit
together for the worker process, exactly as `agents/composition.py` is for the
graph and `api/dependencies/` is for the API. Keeping it in one file is what
lets every other module stay ignorant of the others' dependencies — and what
makes the set of things a worker can do a list you can read in ten seconds.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager

from sqlalchemy import Engine

from app.agents.composition import investigation_runner
from app.agents.runner import InvestigationRunner
from app.application.jobs import JobRegistry
from app.config import Settings
from app.domain.llm import LLMPort
from app.domain.sandbox import SandboxPort
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.launcher import DockerSandbox
from app.sandbox.limits import SandboxLimits
from app.worker.handlers import (
    profile_dataset_handler,
    resume_investigation_handler,
    run_investigation_handler,
)
from app.worker.loop import Worker


def build_sandbox(settings: Settings) -> DockerSandbox:
    """The real, isolated sandbox (ADR-005).

    The worker builds this one and never `InProcessSandbox`, which exists
    only for tests and provides no isolation at all. A test asserts that
    this function returns a `DockerSandbox`, so a substitution here would
    have to be deliberate rather than possible by accident.
    """
    return DockerSandbox(
        image=settings.sandbox_image,
        limits=SandboxLimits(
            memory_mb=settings.sandbox_memory_mb,
            cpus=settings.sandbox_cpus,
            pids_limit=settings.sandbox_pids_limit,
            tmpfs_mb=settings.sandbox_tmpfs_mb,
            timeout_seconds=settings.sandbox_timeout_seconds,
            kill_grace_seconds=settings.sandbox_kill_grace_seconds,
        ),
        host_scratch_dir=settings.sandbox_scratch_dir,
    )


def build_registry(
    *,
    settings: Settings,
    engine: Engine,
    llm: LLMPort | None = None,
    sandbox: SandboxPort | None = None,
) -> JobRegistry:
    """Register every handler this worker can run.

    `llm` defaults to an **empty stub**, which fails loudly on the first call.
    That is deliberate, and it is the same choice `scripts/resume_investigation.py`
    made: ADR-010 ships a port and a stub only, because no provider can be
    verified in this environment, and a worker that quietly produced plausible
    output from a fake model would be the worst possible default. A caller that
    wants the graph's LLM nodes to run must pass a real adapter and say so.

    The resume path genuinely needs no model — everything past the approval
    interrupt is deterministic — so `resume_investigation` works with the empty
    stub and `run_investigation` does not. The failure is loud rather than
    silent, which is the point.
    """
    registry = JobRegistry()
    isolation = sandbox or build_sandbox(settings)

    def runner_factory() -> AbstractContextManager[InvestigationRunner]:
        return investigation_runner(
            settings=settings, engine=engine, llm=llm or StubLLM([]), sandbox=isolation
        )

    registry.register(
        "profile_dataset",
        profile_dataset_handler(
            engine=engine, object_store=S3ObjectStore(settings), sandbox=isolation
        ),
    )
    registry.register("run_investigation", run_investigation_handler(runner_factory=runner_factory))
    registry.register(
        "resume_investigation", resume_investigation_handler(runner_factory=runner_factory)
    )
    return registry


def build_worker(
    *,
    settings: Settings,
    engine: Engine,
    llm: LLMPort | None = None,
    sandbox: SandboxPort | None = None,
    worker_id: str | None = None,
    registry_factory: Callable[[], JobRegistry] | None = None,
) -> Worker:
    registry = (
        registry_factory()
        if registry_factory
        else build_registry(settings=settings, engine=engine, llm=llm, sandbox=sandbox)
    )
    return Worker(
        engine=engine,
        registry=registry,
        worker_id=worker_id,
        lease_seconds=settings.job_lease_seconds,
        heartbeat_interval_seconds=settings.job_heartbeat_interval_seconds,
        poll_interval_seconds=settings.job_poll_interval_seconds,
        reap_interval_seconds=settings.job_reap_interval_seconds,
    )
