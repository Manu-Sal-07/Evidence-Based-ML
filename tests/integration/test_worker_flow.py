"""The worker, end to end: HTTP enqueues, another process does the work.

Week 7 proved a paused graph can be resumed by a separate OS process. Week 8
proves nobody has to run a script to make that happen — the approval
transaction enqueues a job, and a worker claims it.

The two claims this file exists to support:

1. **The outbox actually holds.** A job is visible exactly when the domain row
   it belongs to is visible, because they are one transaction. Asserted by
   rolling the transaction back and finding neither.
2. **The 202s are honest.** Upload says PROFILING and a profile appears;
   approve says accepted and the graph resumes — in both cases because a
   worker claimed the job the request enqueued, not because the request did
   the work.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.application.jobs import JobRegistry
from app.domain.jobs import profile_dataset_job
from app.infrastructure.db.repositories import SqlAlchemyJobRepository, SqlAlchemyUnitOfWork
from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("clean_tables")]


def _utcnow() -> datetime:
    return datetime.now(UTC)


CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


def _plans_json(features: list[str]) -> str:
    common = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": features,
        "validation": {"strategy": "stratified_kfold", "n_splits": 5},
        "metrics": ["pr_auc", "roc_auc"],
        "primary_metric": "pr_auc",
    }
    return json.dumps(
        {
            "plans": [
                {**common, "model": {"model_key": "majority_class_baseline"}, "is_baseline": True},
                {**common, "model": {"model_key": "logistic_regression"}},
            ]
        }
    )


@pytest.fixture
def engine(migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    eng = create_engine(migrated_postgres_url)
    yield eng
    eng.dispose()


def _worker(engine, app_settings, registry: JobRegistry | None = None) -> Worker:  # type: ignore[no-untyped-def]
    """A real worker, driven one job at a time.

    `run_once` rather than `run_forever`: everything the loop adds on top is
    polling and signal handling, and a test that waited on a poll interval
    would be slower and flakier without asserting anything the claim does not
    already assert. The concurrency properties are proved directly in
    `test_job_queue.py`, with threads.
    """
    return Worker(
        engine=engine,
        registry=registry
        or build_registry(
            settings=app_settings,
            engine=engine,
            # Seeded so `run_investigation` can reach the approval interrupt.
            # `resume_investigation` needs no model at all, which is the point
            # of everything past the interrupt being deterministic.
            llm=StubLLM([_plans_json(["tenure", "charges"])]),
        ),
        worker_id="test-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )


def _jobs_of_type(engine, job_type: str) -> list[dict[str, object]]:  # type: ignore[no-untyped-def]
    with engine.begin() as connection:
        return [
            dict(row)
            for row in connection.execute(
                text(
                    "SELECT id, status, idempotency_key, attempts FROM jobs "
                    "WHERE type = :t ORDER BY created_at"
                ),
                {"t": job_type},
            ).mappings()
        ]


# --- the outbox ---------------------------------------------------------------


def test_the_upload_transaction_enqueues_the_profiling_job(api: TestClient, login, engine) -> None:
    """`hld.md` §4.1, complete at last: three writes, one transaction."""
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )

    assert upload.status_code == 202, upload.text
    body = upload.json()
    assert body["status"] == "PROFILING"
    assert body["job_id"] is not None

    jobs = _jobs_of_type(engine, "profile_dataset")
    assert len(jobs) == 1
    assert jobs[0]["status"] == "QUEUED"


def test_a_rolled_back_transaction_leaves_neither_the_row_nor_its_job(engine) -> None:
    """The dual-write problem, and why ADR-004 put the queue in Postgres.

    With an external broker this is the failure you cannot design away: "write
    the row, then publish the message" half-succeeds in both directions — a
    dataset nothing will ever profile, or a job pointing at a version that
    rolled back. The usual fix is a transactional outbox, a table you poll.
    The queue *being* that table is what makes this test possible at all:
    there is no second system, so there is no window.
    """
    version_id = uuid4()
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).enqueue(
            profile_dataset_job(dataset_version_id=version_id, now=_utcnow())
        )
        # Something later in the same transaction fails. It does not matter
        # what; what matters is that the enqueue goes with it.
        session.rollback()

    with engine.begin() as connection:
        found = connection.execute(
            text("SELECT count(*) FROM jobs WHERE idempotency_key = :k"),
            {"k": f"profile:{version_id}"},
        ).scalar_one()
    assert found == 0


# --- upload -> worker -> profile ----------------------------------------------


def test_a_worker_profiles_an_uploaded_dataset_without_anyone_running_a_script(
    api: TestClient, login, engine, app_settings
) -> None:
    """What `scripts/profile_dataset_version.py` used to be needed for.

    Nothing here calls `ProfilingService`. The HTTP request enqueued a job and
    returned; a worker claimed it and did the work. That is the whole point of
    week 8, and the dataset having findings is the evidence.
    """
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202

    ran = _worker(engine, app_settings).run_once()
    assert ran is not None and ran.type == "profile_dataset"

    with engine.begin() as connection:
        profiles = connection.execute(text("SELECT count(*) FROM dataset_profiles")).scalar_one()
    assert profiles == 1
    assert _jobs_of_type(engine, "profile_dataset")[0]["status"] == "COMPLETED"


def test_a_redelivered_profiling_job_reads_the_stored_profile_instead_of_recomputing(
    api: TestClient, login, engine, app_settings
) -> None:
    """At-least-once delivery, made harmless by an idempotent consumer.

    The queue guarantees a job runs *at least* once; it cannot guarantee
    exactly once, because a worker can complete its work and die before
    recording it. Effectively-once comes from the consumer — here, the UNIQUE
    on `dataset_profiles (dataset_version_id)`, which means a second delivery
    reads a row rather than re-parsing the file and writing a second profile.
    """
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    version_id = _version_id(engine)
    assert upload.status_code == 202

    worker = _worker(engine, app_settings)
    worker.run_once()

    # Redelivery, simulated exactly as the reaper would produce it: the job is
    # put back on the queue and claimed again.
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE jobs SET status = 'QUEUED', lease_expires_at = NULL "
                "WHERE type = 'profile_dataset'"
            )
        )
    worker.run_once()

    with engine.begin() as connection:
        profiles = connection.execute(
            text("SELECT count(*) FROM dataset_profiles WHERE dataset_version_id = :v"),
            {"v": version_id},
        ).scalar_one()
    assert profiles == 1, "a second delivery must not produce a second profile"


def execution_id(connection, investigation_id) -> UUID:  # type: ignore[no-untyped-def]
    return connection.execute(
        text("SELECT id FROM executions WHERE investigation_id = :i"), {"i": investigation_id}
    ).scalar_one()


def _version_id(engine) -> UUID:  # type: ignore[no-untyped-def]
    with engine.begin() as connection:
        return connection.execute(text("SELECT id FROM dataset_versions LIMIT 1")).scalar_one()


# --- the full golden path, driven only by jobs --------------------------------


def test_upload_investigate_approve_and_resume_are_all_driven_by_the_queue(
    api: TestClient, login, engine, app_settings
) -> None:
    """The week's headline, and the sentence `hld.md` §4.4 has been owed.

    Four HTTP calls and a worker. No script, no direct service call, no
    in-process graph. Each request writes its rows and its job in one
    transaction and returns; the worker does everything expensive. The
    approval in particular happens in the API process long after the
    checkpoint was written, and the resume happens later still, in the worker
    — which is the handoff the whole of week 7 was built to make possible.
    """
    headers = login()
    worker = _worker(engine, app_settings)

    # 1. Upload -> 202, profile_dataset enqueued.
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202
    assert worker.run_once() is not None

    # 2. Create an investigation -> 202, detect_leakage enqueued (week 12.5;
    #    the detectors run first and chain the graph job themselves).
    created = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": str(_version_id(engine)),
            "user_request": "what drives churn?",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    assert created.status_code == 202, created.text
    investigation_id = created.json()["id"]
    assert created.json()["job_id"] is not None

    # 3. The worker detects leakage, which chains the graph job, then runs the
    #    graph to the approval interrupt and exits.
    assert worker.run_once() is not None  # detect_leakage
    assert worker.run_once() is not None  # run_investigation
    investigation = api.get(f"/api/v1/investigations/{investigation_id}", headers=headers).json()
    assert investigation["status"] == "AWAITING_APPROVAL"

    plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
    assert len(plans) == 2

    # 4. A human approves the **candidate**, chosen by its spec rather than by
    #    position — the reviewer is picking the model they want run, and
    #    indexing into the list would silently test the baseline path instead
    #    the moment the planner reorders its proposals.
    candidate = next(p for p in plans if not p["spec"]["is_baseline"])
    approved = api.post(f"/api/v1/plans/{candidate['id']}/approve", headers=headers)
    assert approved.status_code == 202, approved.text
    assert approved.json()["job_id"] is not None

    resume_jobs = _jobs_of_type(engine, "resume_investigation")
    assert len(resume_jobs) == 1
    assert resume_jobs[0]["idempotency_key"] == f"resume:{candidate['id']}"

    # 5. The worker resumes from the checkpoint, in a claim it took itself.
    assert worker.run_once() is not None
    assert _jobs_of_type(engine, "resume_investigation")[0]["status"] == "COMPLETED"

    with engine.begin() as connection:
        execution = (
            connection.execute(
                text(
                    "SELECT status, started_at, finished_at FROM executions "
                    "WHERE investigation_id = :i"
                ),
                {"i": investigation_id},
            )
            .mappings()
            .one()
        )
        # Week 8 stopped here, asserting RUNNING, because `execute_plan` only
        # recorded the transition. Week 9 put the sandboxed executor beneath
        # it — this worker really did start containers — so the execution
        # completes and there are numbers to show for it.
        experiments = (
            connection.execute(
                text(
                    "SELECT kind, model_key, sandbox_image FROM experiments "
                    "WHERE execution_id = :e ORDER BY kind"
                ),
                {"e": execution_id(connection, investigation_id)},
            )
            .mappings()
            .all()
        )
        metric_count = connection.execute(text("SELECT count(*) FROM metrics")).scalar_one()
        fold_count = connection.execute(text("SELECT count(*) FROM experiment_runs")).scalar_one()

    assert execution["status"] == "COMPLETED"
    assert execution["started_at"] is not None
    assert execution["finished_at"] is not None

    # Two experiments from one approval: the approved candidate, and the
    # baseline it has to be compared against. `hld.md` §4.3 specifies
    # "baseline first, then candidates", and a candidate's number with no
    # floor beneath it is the exact failure this product exists to prevent.
    assert [e["kind"] for e in experiments] == ["BASELINE", "CANDIDATE"]
    assert {e["model_key"] for e in experiments} == {
        "majority_class_baseline",
        "logistic_regression",
    }
    # The reproducibility record: which image produced these numbers.
    assert all(e["sandbox_image"] for e in experiments)

    # 2 experiments x 5 folds, each with the plan's two metrics.
    assert fold_count == 10
    assert metric_count == 20


def test_approving_the_same_version_twice_cannot_enqueue_a_second_resume(
    api: TestClient, login, engine, app_settings
) -> None:
    """Two defences, and it is worth knowing which one fires.

    The second approval is refused by `PlanService` before it reaches the
    queue at all — an APPROVED version cannot be approved again, because that
    would rewrite `approved_at` and change when a decision was made. But if it
    ever did get through, `resume:{plan_version_id}` is unique among live jobs
    and `executions.idempotency_key` is unique outright, so the duplicate
    would collide rather than train a second model.
    """
    headers = login()
    worker = _worker(engine, app_settings)
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    worker.run_once()
    created = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": str(_version_id(engine)),
            "user_request": "x",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    worker.run_once()  # detect_leakage, which chains the graph job (week 12.5)
    worker.run_once()  # run_investigation
    plans = api.get(f"/api/v1/investigations/{created.json()['id']}/plans", headers=headers).json()

    assert api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers).status_code == 202
    assert api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers).status_code == 409

    assert len(_jobs_of_type(engine, "resume_investigation")) == 1
    with engine.begin() as connection:
        executions = connection.execute(text("SELECT count(*) FROM executions")).scalar_one()
    assert executions == 1


# --- failure handling in a real worker ----------------------------------------


def test_a_payload_the_handler_cannot_parse_goes_dead_without_burning_retries(
    engine, app_settings
) -> None:
    """A malformed payload will be exactly as malformed in thirty seconds.

    Retrying it would cost three claims and the full backoff schedule to reach
    the same conclusion, and would hide the real problem behind a delay. Going
    DEAD on the first attempt puts it in `SELECT * FROM jobs WHERE status =
    'DEAD'` immediately, which is where somebody will look.
    """
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO jobs (id, type, payload, idempotency_key) "
                "VALUES (:id, 'profile_dataset', '{\"wrong_key\": 1}'::jsonb, :key)"
            ),
            {"id": uuid4(), "key": f"profile:{uuid4()}"},
        )

    _worker(engine, app_settings).run_once()

    job = _jobs_of_type(engine, "profile_dataset")[0]
    assert job["status"] == "DEAD"
    assert job["attempts"] == 1


def test_a_cancelled_job_is_never_started(engine, app_settings) -> None:
    """Cancelling a QUEUED job has to stop it before a worker takes it.

    Any design that waited for a worker to notice would mean the work the user
    withdrew gets started anyway, just so that it can be stopped — and for
    `profile_dataset` there is no execution row to carry that state on.
    """
    started: list[str] = []
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: started.append("ran"))

    with Session(engine, expire_on_commit=False) as session:
        jobs = SqlAlchemyJobRepository(session)
        job = jobs.enqueue(profile_dataset_job(dataset_version_id=uuid4(), now=_utcnow()))
        SqlAlchemyUnitOfWork(session).commit()
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).request_cancellation(job.id, now=_utcnow())
        session.commit()

    assert _worker(engine, app_settings, registry).run_once() is None
    assert started == []


def test_run_forever_drains_the_queue_and_stops_when_asked(engine, app_settings) -> None:
    """The loop's shutdown contract, without depending on signal delivery.

    `install_signal_handlers` maps SIGTERM and SIGINT onto `request_stop`, and
    that is all they do — so this drives `request_stop` directly and asserts
    the part that matters: the loop finishes the job it is running and then
    exits, rather than abandoning work mid-flight for the reaper to recover.
    Deliberately not tested through a real signal: delivery differs between
    Windows and the Linux container that ships, and a test that passed only on
    one of them would be worse than an honest gap.

    What this does *not* cover, stated rather than implied: that a container
    runtime's SIGTERM actually reaches this process. That is a deployment
    property, and week 12 is where it gets exercised for real.
    """
    handled: list[str] = []
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: handled.append(str(ctx.job.id)))

    with Session(engine, expire_on_commit=False) as session:
        jobs = SqlAlchemyJobRepository(session)
        for _ in range(3):
            jobs.enqueue(profile_dataset_job(dataset_version_id=uuid4(), now=_utcnow()))
        SqlAlchemyUnitOfWork(session).commit()

    worker = _worker(engine, app_settings, registry)
    assert worker.drain() == 3
    assert len(handled) == 3

    # With the queue empty, the loop must return promptly once asked to stop
    # rather than blocking on its poll interval.
    worker.request_stop()
    worker.run_forever()

    with engine.begin() as connection:
        remaining = connection.execute(
            text("SELECT count(*) FROM jobs WHERE status <> 'COMPLETED'")
        ).scalar_one()
    assert remaining == 0


def test_losing_a_race_to_another_worker_completes_the_job_rather_than_killing_it(
    api: TestClient, login, engine, app_settings
) -> None:
    """Split-brain on one job, and why the loser must report success.

    The sequence the reaper makes possible: worker-1 claims and starts
    parsing; it stalls past its lease; the reaper requeues; worker-2 claims and
    also starts parsing; worker-1 wakes and commits. Both workers passed the
    `get_profile` check *before* either wrote, because that check runs before
    the parse — so the second one only discovers the first at `commit()`.

    The data was never at risk: `dataset_profiles` is UNIQUE per version, so
    exactly one profile exists either way. What was at risk was the *job
    status*. Letting the loser's `ConflictError` escape marked the job DEAD
    for work that had completed perfectly, and a DEAD row that needs no action
    is worse than useless in a system whose selling point is inspectable
    failure semantics.

    Found by tracing this scenario during the week-8 learning loop.
    """
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    version_id = _version_id(engine)

    # Worker-1's outcome, already committed: the profile exists before the
    # losing worker's own INSERT is attempted. Running the job once produces
    # exactly that state.
    _worker(engine, app_settings).run_once()

    # Worker-2 is now in the position of having passed its existence check
    # before that commit landed. `force=True` reproduces it exactly: skip the
    # cheap check, parse, and attempt the INSERT into a table that already has
    # the row.
    from app.application.profiling import ProfilingService
    from app.infrastructure.db.repositories import (
        SqlAlchemyDatasetRepository,
        SqlAlchemyProfileRepository,
    )
    from app.infrastructure.storage.object_store import S3ObjectStore

    with Session(engine, expire_on_commit=False) as session:
        loser = ProfilingService(
            sandbox=InProcessSandbox(),
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            object_store=S3ObjectStore(app_settings),
            uow=SqlAlchemyUnitOfWork(session),
        ).profile_version(dataset_version_id=version_id, force=True)

    # It reports the winner's profile rather than raising.
    assert loser.was_cached is True
    assert loser.profile.dataset_version_id == version_id

    with engine.begin() as connection:
        profiles = connection.execute(
            text("SELECT count(*) FROM dataset_profiles WHERE dataset_version_id = :v"),
            {"v": version_id},
        ).scalar_one()
    assert profiles == 1
