"""The sandbox port and the contract that crosses it.

Everything that crosses into or out of the container is one of these models,
serialised as JSON on a mounted path. There is no other channel: no network,
no shared memory, no environment variables, no database handle. If it is not
in this file, the container cannot receive it or return it.

**Both sides of the boundary are in this repository, and only one of them is
trusted.** The worker writes a `SandboxRequest` and reads a `SandboxResult`,
and it reads that result the way it reads any untrusted document — through
Pydantic, with `extra="forbid"`. ADR-005 says to assume the container is
compromised; a compromised container's most plausible move is not a kernel
exploit, it is writing a `result.json` claiming an ROC AUC of 0.99. Schema
validation cannot stop that (week 11's Skeptic is the control that can), but
it does stop a malformed or oversized document from being loaded into the
worker as if it were structured data.

**Why this lives in `domain/` rather than in `sandbox/`.** It was written in
`sandbox/protocol.py` first, and that placement does not survive contact with
the layering: `application/execution.py` is the use case that runs an
experiment, and it would have had to import the launcher to do so — dragging
`app.infrastructure.logging` and the Docker SDK into the application layer
exactly as week 7's `InvestigationRunner` dragged LangGraph in. So the
contract is a port here, the launcher is the adapter, and the composition root
puts them together. Same correction as week 6's `PlannerPort` and week 7's
runner, caught the same way.

Importing nothing but Pydantic and `PlanSpec` is also what lets
`sandbox/runner.py` stay importable inside a minimal image that has no
SQLAlchemy, no boto3 and no Docker SDK.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.domain.plan_spec import PlanSpec

# Bumped when the shape of these documents changes. The worker refuses a
# result whose version it does not know, because "the image is older than the
# worker" is a real state during a rolling deploy and silently misreading a
# field is worse than refusing.
#
# 1.1.0 (week 12.5) added the `leakage` request and outcome kinds. The change
# is additive — every 1.0.0 document still validates — but the version moves
# anyway, because the runner's check is exact equality and that is what makes
# the failure legible: a worker that can ask for leakage detection talking to
# an image that cannot do it fails with "image speaks 1.0.0, request is
# 1.1.0", which names the fix, instead of a discriminator error somebody has
# to decode.
PROTOCOL_VERSION = "1.1.0"

#: The paths the container sees. Constants rather than arguments because they
#: are part of the contract: the image's entrypoint and the worker's mount
#: flags have to agree, and two places writing "/in" by hand is how they stop
#: agreeing.
INPUT_DIR = "/in"
OUTPUT_DIR = "/out"
REQUEST_FILENAME = "request.json"
DATA_FILENAME = "data.csv"
RESULT_FILENAME = "result.json"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- into the container -------------------------------------------------------


class TrainRequest(_Strict):
    """Cross-validate one plan.

    Carries the `PlanSpec` itself rather than a plan version id, because the
    container has no database to look an id up in — and that is the point. A
    sandbox that needed to resolve a reference would need a credential to
    resolve it with.
    """

    kind: Literal["train"] = "train"
    plan: PlanSpec


class ProfileRequest(_Strict):
    """Profile the mounted CSV.

    Week 4 accepted parsing untrusted CSVs in the worker process as a residual
    risk (`threat-model.md` §90.1) with an explicit closing condition: *this
    section is deleted when week 9 moves the parse inside the sandbox.* This
    request is that closing condition.

    The caps travel with the request rather than being compiled into the image
    so that tightening a limit does not require a rebuild — and they stay in
    force inside the container as defence in depth, where the container's
    memory limit converts a cap breach into a kill instead of a clean error.
    """

    kind: Literal["profile"] = "profile"
    max_bytes: int = Field(gt=0)
    max_columns: int = Field(gt=0)
    max_rows: int = Field(gt=0)
    max_cell_bytes: int = Field(gt=0)


class LeakageRequest(_Strict):
    """Run the leakage detectors against the mounted CSV.

    Added in week 12.5, and it exists for the same reason `ProfileRequest`
    does. `LeakageService` parsed the CSV **in the worker process** with a
    direct `pd.read_csv`, which was invisible only because nothing in `src/`
    ever called it — the detectors ran from tests and scripts alone. Wiring
    them into the live path without moving the parse would have put untrusted
    CSV parsing back in the worker and quietly falsified §90's own claim that
    "the parse itself runs inside the sandbox", which week 9 earned.

    The profile travels with the request because the detectors read
    `identifier_rate` and `semantic_type` out of it, and re-deriving those
    inside the container would let week 4's conclusions and this one drift.
    The caps travel for the same defence-in-depth reason they do on
    `ProfileRequest`.
    """

    kind: Literal["leakage"] = "leakage"
    task_type: str = Field(max_length=64)
    target: str = Field(max_length=512)
    time_column: str | None = Field(default=None, max_length=512)
    profile: dict[str, object]
    max_bytes: int = Field(gt=0)
    max_columns: int = Field(gt=0)
    max_rows: int = Field(gt=0)
    max_cell_bytes: int = Field(gt=0)


SandboxRequest = Annotated[
    TrainRequest | ProfileRequest | LeakageRequest, Field(discriminator="kind")
]


class RequestEnvelope(_Strict):
    protocol_version: str = PROTOCOL_VERSION
    request: SandboxRequest


# --- out of the container -----------------------------------------------------


class FoldMetrics(_Strict):
    fold_index: int = Field(ge=0)
    metrics: dict[str, float]
    train_rows: int = Field(ge=0)
    test_rows: int = Field(ge=0)


class TrainOutcome(_Strict):
    kind: Literal["train"] = "train"
    executor_version: str
    folds: list[FoldMetrics] = Field(max_length=64)


class SandboxFinding(_Strict):
    """A `ml.profiling.Finding`, flattened for transport.

    Re-declared rather than shared because the dataclass is not a boundary
    type: `detail` is an arbitrary dict built from dataset content, and this
    is the point at which dataset content crosses from a hostile-assumed
    process into a trusted one. Bounding it here is cheaper than trusting it
    later.
    """

    code: str = Field(max_length=128)
    severity: str = Field(max_length=32)
    detector: str = Field(max_length=128)
    detector_version: str = Field(max_length=32)
    column_name: str | None = Field(default=None, max_length=512)
    confidence: float | None = None
    detail: dict[str, object] = Field(default_factory=dict)


class ProfileOutcome(_Strict):
    kind: Literal["profile"] = "profile"
    profiler_version: str
    profile: dict[str, object]
    findings: list[SandboxFinding] = Field(max_length=4096)


class LeakageOutcome(_Strict):
    """What the leakage detectors found, reported out of the container.

    Reuses `SandboxFinding` rather than declaring a second flattened finding
    type: a leakage finding and a structural finding differ in which detector
    produced them and in nothing else that crosses this boundary, and two
    transport shapes for one concept would only create a way for them to
    drift.
    """

    kind: Literal["leakage"] = "leakage"
    detector_version: str
    findings: list[SandboxFinding] = Field(max_length=4096)


SandboxOutcome = Annotated[
    TrainOutcome | ProfileOutcome | LeakageOutcome, Field(discriminator="kind")
]


class SandboxError(_Strict):
    """A failure the runner recognised and reported itself.

    Distinct from the container dying, which the worker observes from the
    outside as an exit code. The difference matters for the retry decision: a
    runner that reported `invalid_input` has told us the request is wrong and
    will be wrong next time, while a container killed at exit 137 with no
    result file may simply have needed more memory.
    """

    code: str = Field(max_length=64)
    message: str = Field(max_length=2000)


class ResultEnvelope(_Strict):
    protocol_version: str = PROTOCOL_VERSION
    ok: bool
    outcome: SandboxOutcome | None = None
    error: SandboxError | None = None


# --- the port -----------------------------------------------------------------


@dataclass(frozen=True)
class SandboxReport:
    """How the container ended, as the application layer sees it.

    `exit_reason` is the field ADR-005 insists on: *"Kills must be
    attributable... 'Failed' with no reason is useless to a user."* A user told
    only that their experiment failed cannot act; one told `oom_killed` knows
    to shrink the model, and one told `timeout` knows to cut the fold count.

    `result` is `None` when the container died before writing anything — which
    is a different fact from a runner that reported a failure, and the two lead
    to different retry decisions.
    """

    exit_reason: str
    exit_code: int
    duration_seconds: float
    result: ResultEnvelope | None
    logs: str = ""

    @property
    def succeeded(self) -> bool:
        return self.exit_reason == "completed" and self.result is not None and self.result.ok


class SandboxPort(Protocol):
    """Run one request in isolation and report how it ended.

    Deliberately narrow: one method, no lifecycle, no configuration. The whole
    point of ADR-005 is that the caller cannot influence *how* the isolation is
    applied — the flags are the adapter's business, and a port that let a use
    case pass its own limits would be a port that let a use case turn them off.
    """

    def run(self, request: SandboxRequest, *, dataset_path: Path) -> SandboxReport: ...
