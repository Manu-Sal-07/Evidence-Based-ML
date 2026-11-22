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
from sqlalchemy.orm import Session

from app.agents.composition import (
    agent_run_recorder,
    investigation_runner,
    plan_service_factory,
)
from app.agents.metering import metered
from app.agents.planner import Planner
from app.agents.runner import InvestigationRunner
from app.application.jobs import JobRegistry
from app.config import Settings
from app.domain.llm import LLMPort
from app.domain.sandbox import SandboxPort
from app.infrastructure.llm.ollama import OllamaLLM
from app.infrastructure.llm.openai_compatible import OpenAICompatibleLLM
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.launcher import DockerSandbox
from app.sandbox.limits import SandboxLimits
from app.worker.handlers import (
    detect_leakage_handler,
    profile_dataset_handler,
    resume_investigation_handler,
    revise_plan_handler,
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
        daemon_scratch_dir=settings.sandbox_host_scratch_dir,
    )


def build_llm(settings: Settings) -> LLMPort:
    """Resolve `settings.llm_provider` to a real adapter — allow-listed, the
    same shape as `domain/model_registry.py`'s rule for `model_key`: a
    provider name is a string from configuration, never something that
    reaches an import statement.

    "stub" (the default) returns an **empty** `StubLLM`, matching
    `build_registry`'s own documented default: a worker that was never
    explicitly told to use a real provider fails loudly on the first LLM
    call rather than silently running without one.
    """
    if settings.llm_provider == "ollama":
        return OllamaLLM(
            base_url=settings.llm_base_url,
            model_standard=settings.llm_model_standard,
            model_strong=settings.llm_model_strong,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "openai_compatible":
        if not settings.llm_api_key:
            # Dies at boot with a precise message — this module's own file
            # docstring's rule for every setting, applied to the one field
            # that is required for this provider and no other.
            raise ValueError("LLM_PROVIDER=openai_compatible requires LLM_API_KEY to be set")
        return OpenAICompatibleLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model_standard=settings.llm_model_standard,
            model_strong=settings.llm_model_strong,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return StubLLM([])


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
    resolved_llm = llm or StubLLM([])

    def runner_factory() -> AbstractContextManager[InvestigationRunner]:
        return investigation_runner(
            settings=settings, engine=engine, llm=resolved_llm, sandbox=isolation
        )

    # Built directly, not through `investigation_runner`: a human revision has
    # no checkpointer to open and no graph to resume, and opening one anyway
    # per job would hold a connection-pool's worth of Postgres connections for
    # a plan mutation that touches none of the graph's own tables.
    #
    # Metered here for the same reason `investigation_runner` meters: this is
    # the second, and only other, place a `Planner` is built.
    revise_plan_service_factory = plan_service_factory(Planner(metered(resolved_llm)))

    registry.register(
        "profile_dataset",
        profile_dataset_handler(
            engine=engine, object_store=S3ObjectStore(settings), sandbox=isolation
        ),
    )
    registry.register(
        "detect_leakage",
        detect_leakage_handler(
            engine=engine, object_store=S3ObjectStore(settings), sandbox=isolation
        ),
    )
    registry.register("run_investigation", run_investigation_handler(runner_factory=runner_factory))
    registry.register(
        "resume_investigation", resume_investigation_handler(runner_factory=runner_factory)
    )
    registry.register(
        "revise_plan",
        revise_plan_handler(
            engine=engine,
            plan_service_factory=revise_plan_service_factory,
            record_agent_run=agent_run_recorder(lambda: Session(engine, expire_on_commit=False)),
        ),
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
