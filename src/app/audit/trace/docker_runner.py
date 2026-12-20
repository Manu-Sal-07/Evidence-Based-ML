"""`TraceRunner` for code you did not write (ADR-015 Rule 2, ADR-017).

Runs the trace container with the `docker` CLI and returns the same
`PipelineTrace` the local runner does; nothing downstream can tell them apart.
The CLI, not the Docker SDK, so `pip install edml` needs no extra package and
this module imports nothing from `app.infrastructure`.

Everything that comes back from the container is **hostile**: it is the output
of code the user does not trust. `result.json` is size-capped and validated
against a strict schema, the trace file is size-capped and parsed as JSON lines,
and nothing is unpickled (ADR-015, Rule 1).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from app.audit.trace.model import (
    PipelineTrace,
    identify_claimed_score,
    load_capture_index,
    load_events,
)
from app.audit.trace.snapshot import SnapshotTooLarge, snapshot

DEFAULT_IMAGE = "evidence-driven-ml-trace:dev"
#: Anything bigger is a notebook trying to exhaust the parent, not a trace.
MAX_RESULT_BYTES = 2_000_000
MAX_TRACE_BYTES = 100_000_000


def unreadable_by_sandbox(folder: Path, target: Path) -> str | None:
    """Why uid 65534 could not read the mounted folder or the target, or None.

    The container runs as nobody, so on a Linux host the folder needs o+rx and the target o+r.
    Docker Desktop on Windows and macOS does not enforce host modes, which is why this went
    unseen until CI ran on Linux: a 0700 folder there failed as a PermissionError inside the
    container, reported as UNVERIFIABLE. Say it before starting the container instead.
    """
    if os.name != "posix":
        return None
    if folder.stat().st_mode & (stat.S_IROTH | stat.S_IXOTH) != (stat.S_IROTH | stat.S_IXOTH):
        return f"the sandbox runs as uid 65534 and cannot read {folder}: run chmod o+rx on it"
    if not target.stat().st_mode & stat.S_IROTH:
        return f"the sandbox runs as uid 65534 and cannot read {target}: run chmod o+r on it"
    return None


@dataclass(frozen=True)
class TraceLimits:
    memory_mb: int = 2048
    cpus: float = 2.0
    pids_limit: int = 256
    tmpfs_mb: int = 512
    total_timeout: int = 900
    cell_timeout: int = 600
    #: Extra wall-clock beyond the in-container budget before the container is
    #: killed from outside, because the in-container watchdog may itself be hung.
    kill_grace_seconds: int = 30


class _ContainerResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    ok: bool
    timed_out: bool
    error: str | None
    stdout: str


class DockerTraceRunner:
    def __init__(
        self,
        *,
        image: str = DEFAULT_IMAGE,
        limits: TraceLimits | None = None,
        work_dir: Path | None = None,
        root: Path | None = None,
    ) -> None:
        self._work_dir = work_dir
        #: ADR-033: mount a filtered snapshot of this repository, not just the target's folder.
        self._root = root.resolve() if root is not None else None
        self._image = image
        self._limits = limits or TraceLimits()

    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
        target = target.resolve()
        if target.suffix not in (".ipynb", ".py"):
            raise ValueError(f"cannot audit {target.name}: expected a .ipynb or .py file")
        started = time.perf_counter()
        name = f"edml-trace-{uuid.uuid4().hex[:12]}"
        out_dir = tempfile.mkdtemp(prefix="edml-out-", dir=self._work_dir)
        out = Path(out_dir)
        # The container runs as uid 65534 and must be able to write here.
        out.chmod(0o777)
        source, target_arg = target.parent, target.name
        if self._root is None and (reason := unreadable_by_sandbox(source, target)):
            return self._refused(out_dir, reason, started)
        snap: Path | None = None
        if self._root is not None:
            if self._root not in target.parents:
                raise ValueError(f"{target} is not inside the repository root {self._root}")
            snap = Path(tempfile.mkdtemp(prefix="edml-snap-", dir=self._work_dir)) / "repo"
            try:
                snapshot(self._root, snap)
            except SnapshotTooLarge as exc:
                shutil.rmtree(snap.parent, ignore_errors=True)
                return self._refused(out_dir, f"repository snapshot refused: {exc}", started)
            source, target_arg = snap, target.relative_to(self._root).as_posix()
        try:
            outcome = self._run_container(name, source, target_arg, out, seed_offset)
        finally:
            if snap is not None:
                shutil.rmtree(snap.parent, ignore_errors=True)
        trace_file = out / "trace.jsonl"
        events = (
            load_events(trace_file)
            if trace_file.exists() and trace_file.stat().st_size <= MAX_TRACE_BYTES
            else []
        )
        result = outcome or self._read_result(out / "result.json")
        return PipelineTrace(
            runner="docker",
            ok=result.ok,
            timed_out=result.timed_out,
            error=result.error,
            duration_seconds=round(time.perf_counter() - started, 2),
            events=events,
            stdout=result.stdout,
            claimed_score=identify_claimed_score(events, result.stdout),
            artifact_dir=out_dir,
            capture=load_capture_index(out),
        )

    @staticmethod
    def _refused(out_dir: str, reason: str, started: float) -> PipelineTrace:
        return PipelineTrace(
            runner="docker", ok=False, timed_out=False, error=reason,
            duration_seconds=round(time.perf_counter() - started, 2), events=[], stdout="",
            claimed_score=None, artifact_dir=out_dir, capture=None,
        )  # fmt: skip

    def _command(
        self, name: str, source: Path, target: str, out: Path, seed_offset: int
    ) -> list[str]:
        lim = self._limits
        return [
            "docker", "run", "--rm", "--name", name,
            "--network=none",
            "--read-only",
            "--user", "65534:65534",
            "--cap-drop=ALL",
            "--security-opt", "no-new-privileges",
            "--memory", f"{lim.memory_mb}m",
            "--memory-swap", f"{lim.memory_mb}m",
            "--cpus", str(lim.cpus),
            "--pids-limit", str(lim.pids_limit),
            "--tmpfs", f"/tmp:rw,nosuid,size={lim.tmpfs_mb}m",  # noqa: S108
            "--mount", f"type=bind,source={source},target=/input,readonly",
            "--mount", f"type=bind,source={out},target=/output",
            self._image,
            "--target", target,
            *(["--repository"] if self._root is not None else []),
            "--total-timeout", str(lim.total_timeout),
            "--cell-timeout", str(lim.cell_timeout),
            "--seed-offset", str(seed_offset),
        ]  # fmt: skip

    def _run_container(
        self, name: str, source: Path, target: str, out: Path, seed_offset: int
    ) -> _ContainerResult | None:
        """Run it. Returns a synthetic result only when the container was killed
        from outside or could not start; otherwise None (read `result.json`)."""
        deadline = self._limits.total_timeout + self._limits.kill_grace_seconds
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                self._command(name, source, target, out, seed_offset),
                capture_output=True,
                text=True,
                timeout=deadline,
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)  # noqa: S603, S607
            return _ContainerResult(
                ok=False, timed_out=True, error=f"container killed after {deadline}s", stdout=""
            )
        except FileNotFoundError:
            return _ContainerResult(
                ok=False, timed_out=False, error="the `docker` command was not found", stdout=""
            )
        if done.returncode == 125 or (done.returncode != 0 and not (out / "result.json").exists()):
            reason = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "unknown"
            oom = done.returncode == 137
            return _ContainerResult(
                ok=False,
                timed_out=False,
                error="the container ran out of memory" if oom else f"container failed: {reason}",
                stdout="",
            )
        return None

    @staticmethod
    def _read_result(path: Path) -> _ContainerResult:
        try:
            if path.stat().st_size > MAX_RESULT_BYTES:
                raise ValueError("result.json is implausibly large")
            return _ContainerResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, ValidationError) as exc:
            return _ContainerResult(
                ok=False,
                timed_out=False,
                error=f"the container produced no valid result ({type(exc).__name__})",
                stdout="",
            )
