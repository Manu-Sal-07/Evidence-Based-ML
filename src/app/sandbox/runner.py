"""The process inside the container.

    python -m app.sandbox.runner

**This module is the only code in the repository that is assumed to be
compromised.** ADR-005's framing, and it decides everything about how it is
written: it reads two files from a read-only mount, writes one file to a
writable mount, and exits. It opens no socket, reads no environment variable,
holds no credential, and has no database to talk to. If someone found a
remote-code-execution bug in pandas and reached it through a crafted CSV, what
they would land in is a process with `--network=none`, `--cap-drop=ALL`, a
read-only rootfs, a non-root uid, a memory ceiling and a pid ceiling.

It takes **no command-line arguments**. Paths are constants in
`protocol.py` shared with the launcher, so there is no argument parsing to get
wrong and nothing a caller could point at a different file.

Three rules it follows, all of which exist to make the outside's job possible:

1. **Always write a result file, even on failure.** A missing file and a
   crashed container look identical from outside, and the launcher has to be
   able to tell "the runner rejected your request" from "the kernel killed
   us". A runner that raised without writing would throw that away.
2. **Exit non-zero whenever the result is not ok.** Belt and braces: the
   launcher checks both, because either signal alone has a failure mode.
3. **Never let an exception escape with a traceback into the result.** The
   error is a code and a bounded message. A traceback is a string built partly
   from dataset content, and dataset content is exactly what we are treating
   as hostile.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from app.domain.errors import AppError
from app.domain.sandbox import (
    DATA_FILENAME,
    INPUT_DIR,
    OUTPUT_DIR,
    PROTOCOL_VERSION,
    REQUEST_FILENAME,
    RESULT_FILENAME,
    FoldMetrics,
    LeakageOutcome,
    LeakageRequest,
    ProfileOutcome,
    ProfileRequest,
    RequestEnvelope,
    ResultEnvelope,
    SandboxError,
    SandboxFinding,
    TrainOutcome,
    TrainRequest,
)

#: Exit codes. Distinct from the kernel's (137 for a kill) and from Python's
#: default 1, so "the runner decided to fail" is never confused with "the
#: runner was killed" or "the interpreter itself blew up on import".
EXIT_OK = 0
EXIT_FAILED = 10


def main(input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR) -> int:
    """Read the request, do the work, write the result. Never raise.

    The directories are parameters with the contract's constants as defaults
    purely so tests can drive this in-process against a temp directory. In the
    container they are never passed — the image's entrypoint takes no
    arguments at all.
    """
    result_path = Path(output_dir) / RESULT_FILENAME
    try:
        envelope = _read_request(Path(input_dir) / REQUEST_FILENAME)
        outcome = _dispatch(envelope, Path(input_dir) / DATA_FILENAME)
        result = ResultEnvelope(ok=True, outcome=outcome)
    except _RunnerError as exc:
        result = ResultEnvelope(ok=False, error=SandboxError(code=exc.code, message=exc.message))
    except AppError as exc:
        # A typed domain error — a plan naming a column the dataset does not
        # have, a model key with no executor. Reported under its own code
        # rather than as "unhandled", because the launcher and week 8's queue
        # read that distinction: this request is wrong and will be exactly as
        # wrong on a retry, so it must not consume the retry budget.
        result = ResultEnvelope(ok=False, error=SandboxError(code=exc.code, message=str(exc)))
    except Exception as exc:  # noqa: BLE001 - nothing may escape; see the docstring
        # The type name is safe and useful; `str(exc)` may embed a column name
        # or a cell value, so it is truncated by the model's own max_length
        # rather than trusted to be short.
        result = ResultEnvelope(
            ok=False,
            error=SandboxError(code="unhandled", message=f"{type(exc).__name__}: {exc}"),
        )
        # To stderr, which the launcher captures as container logs and logs at
        # debug. Never into the result document.
        traceback.print_exc(file=sys.stderr)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(result.model_dump_json(), encoding="utf-8")
    return EXIT_OK if result.ok else EXIT_FAILED


class _RunnerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _read_request(path: Path) -> RequestEnvelope:
    if not path.exists():
        raise _RunnerError("missing_request", f"no request at {path.name}")
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _RunnerError("unreadable_request", f"request is not valid JSON: {exc}") from exc

    envelope = RequestEnvelope.model_validate(raw)
    if envelope.protocol_version != PROTOCOL_VERSION:
        # A rolling deploy can pair a new worker with an old image. Refusing is
        # the only safe answer: silently misreading a field would produce
        # numbers that look fine and mean something else.
        raise _RunnerError(
            "protocol_mismatch",
            f"image speaks {PROTOCOL_VERSION}, request is {envelope.protocol_version}",
        )
    return envelope


def _dispatch(
    envelope: RequestEnvelope, data_path: Path
) -> TrainOutcome | ProfileOutcome | LeakageOutcome:
    if not data_path.exists():
        raise _RunnerError("missing_data", f"no dataset at {data_path.name}")

    request = envelope.request
    if isinstance(request, TrainRequest):
        return _train(request, data_path)
    if isinstance(request, LeakageRequest):
        return _leakage(request, data_path)
    return _profile(request, data_path)


def _train(request: TrainRequest, data_path: Path) -> TrainOutcome:
    # Imported here rather than at module scope so that a `profile` request
    # never pays scikit-learn's import cost — which is seconds, on every
    # container start, for a task that does not use it.
    import pandas as pd

    from app.ml.training import run_plan

    try:
        frame = pd.read_csv(data_path)
    except Exception as exc:  # noqa: BLE001 - a hostile CSV, reported not raised
        raise _RunnerError("unparsable_dataset", f"{type(exc).__name__}: {exc}") from exc

    result = run_plan(request.plan, frame)
    if not result.fold_results:
        # An empty result would be stored as "the experiment ran and produced
        # nothing", which reads as a legitimate outcome. It is not one.
        raise _RunnerError("no_folds", "the validation strategy produced no folds")

    return TrainOutcome(
        executor_version=result.executor_version,
        folds=[
            FoldMetrics(
                fold_index=fold.fold_index,
                metrics=fold.metrics,
                train_rows=fold.train_rows,
                test_rows=fold.test_rows,
            )
            for fold in result.fold_results
        ],
    )


def _leakage(request: LeakageRequest, data_path: Path) -> LeakageOutcome:
    """Run week 5's detectors against the mounted CSV, inside the container.

    The detectors are unchanged and were already present in this image —
    `deploy/sandbox.Dockerfile` copies `src/app/ml` wholesale, so
    `ml/leakage.py` has been sitting here since week 9 without anything ever
    calling it. What week 12.5 added is the request kind that reaches it.

    The caps are applied to the read for the same reason `_profile` applies
    them: a detector cannot be trusted to be the first thing that notices a
    ten-million-column CSV.
    """
    import pandas as pd

    from app.domain.problem_spec import ProblemSpec
    from app.ml.leakage import DETECTOR_VERSION, LeakageContext, run_detectors

    try:
        frame = pd.read_csv(data_path, nrows=request.max_rows)
    except Exception as exc:  # noqa: BLE001 - a hostile CSV, reported not raised
        raise _RunnerError("unparsable_dataset", f"{type(exc).__name__}: {exc}") from exc

    # Constructed directly rather than re-validated: the caller already ran
    # `validate_against_profile` before spending a container on this, and
    # validating twice would mean two places that can disagree about what a
    # valid spec is.
    spec = ProblemSpec(
        task_type=request.task_type,  # type: ignore[arg-type]  # validated by the caller
        target=request.target,
        time_column=request.time_column,
    )
    findings = run_detectors(LeakageContext(frame=frame, profile=request.profile, spec=spec))
    return LeakageOutcome(
        detector_version=DETECTOR_VERSION,
        findings=[
            SandboxFinding(
                code=finding.code,
                severity=finding.severity,
                detector=finding.detector,
                detector_version=finding.detector_version,
                column_name=finding.column_name,
                confidence=finding.confidence,
                detail=finding.detail,
            )
            for finding in findings
        ],
    )


def _profile(request: ProfileRequest, data_path: Path) -> ProfileOutcome:
    from app.ml.profiling import ParseLimits, profile_csv

    limits = ParseLimits(
        max_bytes=request.max_bytes,
        max_columns=request.max_columns,
        max_rows=request.max_rows,
        max_cell_bytes=request.max_cell_bytes,
    )
    result = profile_csv(data_path, limits=limits)
    return ProfileOutcome(
        profiler_version=result.profiler_version,
        profile=result.profile,
        findings=[
            SandboxFinding(
                code=finding.code,
                severity=finding.severity,
                detector=finding.detector,
                detector_version=finding.detector_version,
                column_name=finding.column_name,
                confidence=finding.confidence,
                detail=finding.detail,
            )
            for finding in result.findings
        ],
    )


if __name__ == "__main__":
    raise SystemExit(main())
