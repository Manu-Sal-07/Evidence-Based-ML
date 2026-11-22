"""The job queue's domain model: states, transitions, and the retry policy.

Pure. No SQL, no worker, no clock of its own — every function takes `now` as
an argument, because a retry schedule that reads the wall clock internally is
a retry schedule you can only test by sleeping.

ADR-004 chose a Postgres table over Celery, and the decisive argument was the
**dual-write problem**: with an external broker, "write the row, then publish
the message" can half-succeed. You get a dataset with no profiling job, or a
job for a dataset version that was rolled back. The standard fix is a
transactional outbox — a table you poll. With the queue already in Postgres,
the outbox *is* the queue, and `INSERT INTO jobs` is just the third statement
of a transaction that was happening anyway (`hld.md` §4.1, §4.4).

Everything below exists to make one sentence true: **delivery is at-least-once
and side effects happen exactly once.** The queue supplies the first half; the
consumer supplies the second, via the unique indexes on
`executions.idempotency_key` and `dataset_profiles (dataset_version_id)`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from app.domain.errors import AppError, ServiceUnavailableError
from app.domain.ids import new_id

# --- what a job may be --------------------------------------------------------

# An allow-list, resolved by a registry, for the same reason `model_key` is
# (`domain/model_registry.py`): a job type is a string that arrives from a
# database row, and a string from a row must never reach `importlib` or
# `eval`. A row whose `type` is not in this set is a corrupted or malicious
# row, and the worker refuses it rather than guessing.
JobType = Literal[
    "profile_dataset",
    "detect_leakage",
    "run_investigation",
    "resume_investigation",
    "revise_plan",
]

JOB_TYPES: frozenset[str] = frozenset(
    (
        "profile_dataset",
        "detect_leakage",
        "run_investigation",
        "resume_investigation",
        "revise_plan",
    )
)

# `data-model.md` §3.7 specified five statuses. Two more are added here, and
# the reason is stated rather than assumed: cancellation has to be
# representable on the **job**, not only on the `executions` row it may
# produce.
#
# Two failures force it. A QUEUED job that is cancelled must never start, and
# nothing downstream can express that — by the time a handler could check an
# execution's status, a worker has already claimed the job and begun work the
# user asked not to happen. And `profile_dataset` has no execution row at all,
# so a cancellation modelled only on `executions` would be a feature that
# silently does not exist for two of the three job types.
JobStatus = Literal[
    "QUEUED",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "DEAD",
    "CANCEL_REQUESTED",
    "CANCELLED",
]

#: Statuses a worker currently holds a lease on. The reaper looks for exactly
#: these, and `CANCEL_REQUESTED` is in the set because a cancelled job whose
#: worker then dies must still be recoverable — otherwise asking to cancel
#: would be a way to leak a row nothing will ever clean up.
LEASED_STATUSES: frozenset[str] = frozenset(("RUNNING", "CANCEL_REQUESTED"))

#: Terminal. Nothing transitions out of these.
TERMINAL_STATUSES: frozenset[str] = frozenset(("COMPLETED", "DEAD", "CANCELLED"))


@dataclass(frozen=True)
class Job:
    """One unit of deferred work.

    `payload` is a JSONB document of **ids**, never objects — the same
    constraint week 7 put on graph state, and for the same reason: a job row
    may be claimed by a different process, on a different machine, after a
    redeploy. Anything that cannot survive a JSON round trip cannot survive
    that gap.

    `idempotency_key` is derived from what the job is *about*
    (`profile:{dataset_version_id}`), never random. Two concurrent uploads of
    the same bytes, or a retried HTTP request, must produce one job — and the
    unique index is what decides that, not a prior `SELECT`.
    """

    id: UUID
    type: str
    payload: Mapping[str, Any]
    status: JobStatus
    idempotency_key: str
    created_at: datetime
    priority: int = 100
    attempts: int = 0
    max_attempts: int = 3
    run_after: datetime | None = None
    lease_expires_at: datetime | None = None
    locked_by: str | None = None
    last_error: str | None = None
    updated_at: datetime | None = None

    @property
    def attempts_remaining(self) -> int:
        return max(0, self.max_attempts - self.attempts)


# --- failure classification ---------------------------------------------------


class FailureAction(Enum):
    """What the queue does with a handler that raised.

    The three-way split is the answer to a question week 8 had to settle
    explicitly: the planner already retries once internally (week 6's
    reprompt-once-then-fail), so a queue that retried everything would
    multiply the two — three job attempts times two prompts is six LLM calls
    billed for one investigation, and the user waits out the full backoff
    schedule to be told something the first attempt already knew.
    """

    #: Transient and worth another attempt: a connection reset, S3 timing out,
    #: an OOM kill, anything unexpected. Backoff, then requeue.
    RETRY = "retry"
    #: Permanent. The input is wrong and will be exactly as wrong in thirty
    #: seconds, so retrying buys nothing but delay. Straight to DEAD.
    DEAD = "dead"
    #: The user asked for this to stop.
    CANCELLED = "cancelled"


class JobCancelled(Exception):
    """Raised by a handler that observed a cancellation request.

    Not an `AppError`: it is not a failure. It is the handler cooperating,
    which is why it gets its own class rather than being smuggled through the
    error hierarchy where some future `except AppError` would swallow it.
    """


def classify_failure(exc: BaseException) -> FailureAction:
    """Decide whether an exception earns a retry.

    The rule in one line: **retry infrastructure, never retry input.**

    `ServiceUnavailableError` is the domain's own "a dependency is down", so
    it retries. The other typed domain errors — `NotFoundError`,
    `InvalidInputError`, `ConflictError`, `AuthorizationError` — describe
    something about the request itself, and no amount of waiting changes a
    dataset version that does not exist. Those go DEAD immediately, which
    surfaces the problem in seconds instead of after the full retry budget.

    Anything that is not an `AppError` at all is an unexpected exception — a
    bug, a driver error, a killed process — and those are precisely the
    failures that are often transient. They retry.

    Note what is *absent*: a handler that completes normally after recording a
    domain failure (the planner produced nothing valid; the graph parked the
    investigation in NEEDS_LLM) never reaches here. That is a **result**, not
    an error, and the job is COMPLETED. The handler decides, not the queue.
    """
    if isinstance(exc, JobCancelled):
        return FailureAction.CANCELLED
    if isinstance(exc, ServiceUnavailableError):
        return FailureAction.RETRY
    if isinstance(exc, AppError):
        return FailureAction.DEAD
    return FailureAction.RETRY


# --- retry schedule -----------------------------------------------------------


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with full jitter.

    **Why exponential:** a dependency that just failed is usually a dependency
    under stress. Retrying at a constant interval keeps the same load on it
    while it tries to recover, which is how a brief outage becomes a long one.

    **Why jitter, and why it is not optional:** an LLM provider going down
    fails every in-flight job at roughly the same instant. With a fixed
    schedule all of them retry at the same instant too, and keep doing so in
    lockstep — a self-inflicted thundering herd that re-creates the spike on
    every round. Full jitter (a uniform draw over `[0, delay]`) spreads the
    retries out, at the cost of some jobs retrying sooner than the nominal
    backoff.

    The randomness is injected rather than read from the `random` module
    directly, so the schedule is a pure function under test and the "with
    jitter disabled the sequence is exactly 1s, 2s, 4s" assertion is possible
    at all.
    """

    base_seconds: float = 1.0
    multiplier: float = 2.0
    #: Caps the tail. Without it, attempt 12 of a long-lived job schedules
    #: itself a month out and the row looks like a leak.
    max_seconds: float = 300.0
    jitter: bool = True
    rng: Callable[[], float] = field(default=random.random, compare=False, repr=False)

    def delay_for(self, attempts: int) -> timedelta:
        """How long to wait before attempt number `attempts + 1`.

        `attempts` is the count *already* made, so the first failure (attempts
        == 1) waits `base_seconds`.
        """
        exponent = max(0, attempts - 1)
        nominal = min(self.base_seconds * (self.multiplier**exponent), self.max_seconds)
        if not self.jitter:
            return timedelta(seconds=nominal)
        return timedelta(seconds=nominal * self.rng())

    def next_run_after(self, *, attempts: int, now: datetime) -> datetime:
        return now + self.delay_for(attempts)


def should_retry(*, attempts: int, max_attempts: int) -> bool:
    """Whether a failed job has budget left.

    Reads trivially, and it is worth being explicit about what `attempts`
    means here, because it is the one genuinely counter-intuitive part of the
    design: **`attempts` is incremented when the job is claimed, not when it
    fails** (`data-model.md` §3.7).

    A worker that is OOM-killed, `SIGKILL`ed, or loses power never reaches its
    failure handler, so a counter incremented on failure never moves for
    exactly the jobs most likely to be poison. Such a job would be reaped,
    requeued, and kill the next worker, forever. Counting at claim time means
    even a hard kill is counted, so the job exhausts its budget and goes DEAD
    like anything else.
    """
    return attempts < max_attempts


# --- lease outcomes -----------------------------------------------------------


class LeaseState(Enum):
    """What a heartbeat learned.

    A lease is deliberately *not* a row lock. A lock is held by a connection
    and dies with it: invisible to everyone else, and impossible for a reaper
    to act on, because from outside there is no difference between "a worker
    is busy" and "a worker is gone". A lease is a timestamp in a column —
    anyone can read it, and `lease_expires_at < now()` is a fact a plain
    `UPDATE` can recover from.

    The cost of that choice is this enum. A lock cannot be stolen; a lease
    can, if the worker was paused long enough for the reaper to conclude it
    was dead. So the heartbeat is not fire-and-forget — it reports back, and
    a worker told `LOST` must stop immediately, because another worker is
    already running the same job.
    """

    EXTENDED = "extended"
    CANCEL_REQUESTED = "cancel_requested"
    LOST = "lost"


def lease_expiry(*, now: datetime, lease_seconds: int) -> datetime:
    return now + timedelta(seconds=lease_seconds)


@dataclass(frozen=True)
class FailureResolution:
    """What to write to the row after a handler raised.

    A value object rather than a pair of `if`s in the worker, because this is
    the queue's entire failure policy and it should be assertable without a
    database, a worker, or a clock. Every branch below is a unit test.
    """

    action: FailureAction
    #: When the job should next become visible to a claim. `None` means never
    #: — the job is terminal, either DEAD or CANCELLED.
    retry_at: datetime | None


def resolve_failure(
    exc: BaseException,
    *,
    attempts: int,
    max_attempts: int,
    policy: RetryPolicy,
    now: datetime,
) -> FailureResolution:
    """Combine "is this retryable?" with "is there budget left?".

    The order matters and is easy to get backwards: classification comes
    first. A job that has attempts remaining still goes straight to DEAD if
    the failure is a bad dataset version id, because a retry budget is
    permission to try again, not a reason to.
    """
    action = classify_failure(exc)
    if action is FailureAction.CANCELLED:
        return FailureResolution(action=action, retry_at=None)
    if action is FailureAction.DEAD:
        return FailureResolution(action=action, retry_at=None)
    if not should_retry(attempts=attempts, max_attempts=max_attempts):
        # Out of budget. The action becomes DEAD even though the failure was
        # retryable in principle — which is the distinction `last_error`
        # preserves for whoever reads the row later.
        return FailureResolution(action=FailureAction.DEAD, retry_at=None)
    return FailureResolution(
        action=FailureAction.RETRY,
        retry_at=policy.next_run_after(attempts=attempts, now=now),
    )


# --- constructing jobs --------------------------------------------------------
#
# One function per job type, here in the domain rather than at each call site,
# because the *idempotency key* is the contract between producer and consumer
# and it must be derived identically everywhere. A key built inline at two
# call sites is a key that will disagree at two call sites.


def profile_dataset_job(*, dataset_version_id: UUID, now: datetime) -> Job:
    """Enqueued by the upload transaction (`hld.md` §4.1).

    Keyed on the dataset version, which is content-addressed and immutable
    (week 3) — so a retried upload of identical bytes, or two clients racing
    the same file, produce one profiling job rather than two identical
    expensive ones.
    """
    return Job(
        id=new_id(),
        type="profile_dataset",
        payload={"dataset_version_id": str(dataset_version_id)},
        status="QUEUED",
        idempotency_key=f"profile:{dataset_version_id}",
        created_at=now,
        run_after=now,
    )


def detect_leakage_job(*, investigation_id: UUID, now: datetime) -> Job:
    """Enqueued when an investigation is created, **before** the graph runs.

    Week 12.5. Leakage detection needs a `ProblemSpec`, so it cannot run at
    upload time alongside profiling — the target does not exist yet. It also
    must run *before* `investigate_dataset`, which reads the findings it
    writes rather than computing them. Until this job existed, nothing in
    `src/` called the detectors at all: they ran from tests and scripts only,
    so `leakage_summary()` returned empty for every real investigation and
    the leakage gate in plan validation never fired once in production.

    Keyed on the investigation for the same reason `run_investigation` is:
    one investigation, one detection pass. A duplicate delivery re-runs
    detection, which is safe — `LeakageService.detect` replaces the findings
    for its own detector family rather than appending to them.
    """
    return Job(
        id=new_id(),
        type="detect_leakage",
        payload={"investigation_id": str(investigation_id)},
        status="QUEUED",
        idempotency_key=f"leakage:{investigation_id}",
        created_at=now,
        run_after=now,
    )


def run_investigation_job(*, investigation_id: UUID, now: datetime) -> Job:
    """Enqueued when an investigation is created.

    Runs the graph from the beginning to the approval interrupt: profiling
    lookups, leakage, then two LLM calls. Minutes of work, and CLAUDE.md §6
    forbids it inside a request.
    """
    return Job(
        id=new_id(),
        type="run_investigation",
        payload={"investigation_id": str(investigation_id)},
        status="QUEUED",
        idempotency_key=f"investigate:{investigation_id}",
        created_at=now,
        run_after=now,
    )


def revise_plan_job(
    *, plan_version_id: UUID, requested_change: str, reason: str, now: datetime
) -> Job:
    """Enqueued by `POST /plans/{id}/revise` — week 13's Engineer Override.

    `requested_change` and `reason` travel in the payload as plain text, not
    ids: a human's own words, not a reference to something re-loadable from
    the database. They are treated as untrusted input by the handler exactly
    as dataset column names are, and they never reach the sandbox or any
    interpreter.

    Keyed on the **plan version being replaced**, matching
    `resume_investigation_job`'s reasoning for keying on the plan version
    rather than the investigation: an investigation can have more than one
    PROPOSED plan, and a duplicate submit against the same target version
    must produce one job, not one per plan.
    """
    return Job(
        id=new_id(),
        type="revise_plan",
        payload={
            "plan_version_id": str(plan_version_id),
            "requested_change": requested_change,
            "reason": reason,
        },
        status="QUEUED",
        idempotency_key=f"revise:{plan_version_id}",
        created_at=now,
        run_after=now,
        priority=50,
    )


def resume_investigation_job(
    *, investigation_id: UUID, plan_version_id: UUID, now: datetime
) -> Job:
    """The third write of the approval transaction (`hld.md` §4.4).

    Keyed on the **plan version**, not the investigation, and matching
    `executions.idempotency_key` deliberately: one approved version, one
    execution, one resume. Keying on the investigation would collide with a
    week-11 revision legitimately resuming the same investigation a second
    time.

    Higher priority (lower number) than profiling, because a human is sitting
    in front of the approval they just gave, and nobody is watching an upload.
    """
    return Job(
        id=new_id(),
        type="resume_investigation",
        payload={
            "investigation_id": str(investigation_id),
            "plan_version_id": str(plan_version_id),
        },
        status="QUEUED",
        idempotency_key=f"resume:{plan_version_id}",
        created_at=now,
        run_after=now,
        priority=50,
    )
