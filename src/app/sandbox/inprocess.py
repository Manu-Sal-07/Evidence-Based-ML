"""A `SandboxPort` that runs the runner in this process, with no isolation.

**This provides no security whatsoever, and that is not a caveat — it is the
entire description.** No memory limit, no pid limit, no network namespace, no
dropped capabilities, no read-only rootfs. A hostile CSV that reaches it
reaches the calling process with all of that process's privileges, which is
precisely the situation `threat-model.md` §90.1 recorded as an accepted
residual risk and week 9 exists to end.

It exists for one reason: the test suite. Roughly two dozen profiling and
execution tests care about *what gets stored* — profiles, findings,
experiments, folds, metrics, exit reasons — and nothing about namespaces.
Running each of those through a real container would add a container start to
every one and make the whole suite depend on an image build. The isolation
properties get their own tests, against a real container, where they are
actually the subject.

What makes the substitution honest rather than a hole in the testing: it drives
`runner.main` itself, the same function the image's entrypoint calls, over the
same JSON contract on the same directory layout. The code path under test is
the real one. Only the walls around it are missing.

`ProfilingService` and `ExecutionService` both take a `SandboxPort` as a
**required** constructor argument, so choosing this one is always a visible
line at a call site. Week 7 and week 8 each shipped a bug from an optional
dependency that silently switched off a rule; a sandbox that defaulted to "no
sandbox" would be the worst instance of that pattern in the codebase.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from app.domain.sandbox import (
    DATA_FILENAME,
    REQUEST_FILENAME,
    RESULT_FILENAME,
    RequestEnvelope,
    ResultEnvelope,
    SandboxReport,
    SandboxRequest,
)

#: What `runner.main` returns when it wrote a failure result. Mirrored from
#: `runner.EXIT_FAILED` rather than imported, so this module keeps working if
#: the runner is ever split out of this package.
_EXIT_FAILED = 10


class InProcessSandbox:
    """Runs `runner.main` against a temp directory. Tests only."""

    def __init__(self, *, scratch_dir: str | None = None) -> None:
        self._scratch = scratch_dir

    def run(self, request: SandboxRequest, *, dataset_path: Path) -> SandboxReport:
        # Imported here rather than at module scope: `runner` pulls in pandas
        # and, for a train request, scikit-learn. Deferring keeps merely
        # importing this module cheap.
        import shutil

        from app.sandbox.runner import main

        started = time.monotonic()
        with tempfile.TemporaryDirectory(dir=self._scratch, prefix="inproc-sandbox-") as scratch:
            root = Path(scratch)
            input_dir, output_dir = root / "in", root / "out"
            input_dir.mkdir()
            output_dir.mkdir()

            (input_dir / REQUEST_FILENAME).write_text(
                RequestEnvelope(request=request).model_dump_json(), encoding="utf-8"
            )
            shutil.copyfile(dataset_path, input_dir / DATA_FILENAME)

            exit_code = main(str(input_dir), str(output_dir))
            result_path = output_dir / RESULT_FILENAME
            result = (
                ResultEnvelope.model_validate_json(result_path.read_text(encoding="utf-8"))
                if result_path.exists()
                else None
            )

        return SandboxReport(
            # There is no container, so there is no kernel to kill us: the only
            # two outcomes reachable here are the runner succeeding and the
            # runner reporting a failure. `oom_killed` and `timeout` are
            # unreachable by construction, which is exactly why the tests that
            # care about those use the Docker adapter.
            exit_reason="completed" if exit_code != _EXIT_FAILED else "nonzero_exit",
            exit_code=exit_code,
            duration_seconds=time.monotonic() - started,
            result=result,
        )
