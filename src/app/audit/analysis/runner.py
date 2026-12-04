"""Parent-side: start the analysis worker and read its JSON answer.

No pickle here, by contract. The worker's output is parsed as hostile: size
cap, strict schema. If the worker cannot be started, times out, crashes or
returns nonsense, the answer is an `unverifiable` result with the reason, never
an exception that aborts the audit and never a guess.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Protocol

import psutil
from pydantic import ValidationError

from app.audit.analysis.models import (
    FIDELITY_TOLERANCE,
    MAX_RESULT_BYTES,
    ReplayRequest,
    ReplayResult,
)
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.trace.notebook_runner import kill_process_tree


class AnalysisRunner(Protocol):
    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult: ...


def failed(plan: ReconstructionPlan, tolerance: float, reason: str) -> ReplayResult:
    return ReplayResult(
        status="unverifiable", claimed_score=plan.claimed_value, tolerance=tolerance, reason=reason
    )


def read_result(path: Path, plan: ReconstructionPlan, tolerance: float) -> ReplayResult:
    try:
        if path.stat().st_size > MAX_RESULT_BYTES:
            return failed(
                plan, tolerance, "the analysis worker returned an implausibly large result"
            )
        return ReplayResult.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        return failed(
            plan, tolerance, f"the analysis worker returned no valid result ({type(exc).__name__})"
        )


class LocalAnalysisRunner:
    """A subprocess: your own code, your own machine (ADR-015, local mode)."""

    def __init__(self, *, timeout: int = 900) -> None:
        self._timeout = timeout

    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult:
        with tempfile.TemporaryDirectory(prefix="edml-analysis-") as scratch:
            request = Path(scratch) / "request.json"
            out = Path(scratch) / "result.json"
            request.write_text(
                ReplayRequest(
                    plan=plan, tolerance=tolerance, entity_columns=entity_columns
                ).model_dump_json(),
                encoding="utf-8",
            )
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                [
                    sys.executable, "-m", "app.audit.analysis.worker",
                    "--dir", str(artifact_dir), "--request", str(request), "--out", str(out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )  # fmt: skip
            try:
                _, stderr = process.communicate(timeout=self._timeout)
            except subprocess.TimeoutExpired:
                kill_process_tree(psutil.Process(process.pid))
                process.communicate()
                return failed(plan, tolerance, f"the analysis worker exceeded {self._timeout}s")
            if process.returncode != 0 or not out.exists():
                last = stderr.strip().splitlines()[-1] if stderr.strip() else "no output"
                return failed(plan, tolerance, f"the analysis worker failed: {last[:200]}")
            return read_result(out, plan, tolerance)


class DockerAnalysisRunner:
    """The same worker in the trace container, for captures made by code you did not write.

    The capture is unpickled here, so this is where it must be contained (ADR-015, Rule 1):
    no network, read-only rootfs, non-root, no capabilities, resource limits. The capture is
    mounted read-only; `/output` is the only writable path and holds just the request/result.
    """

    def __init__(
        self,
        *,
        image: str = "evidence-driven-ml-trace:dev",
        memory_mb: int = 2048,
        cpus: float = 2.0,
        pids_limit: int = 256,
        timeout: int = 900,
    ) -> None:
        self._image = image
        self._memory_mb = memory_mb
        self._cpus = cpus
        self._pids_limit = pids_limit
        self._timeout = timeout

    def _command(self, name: str, artifact_dir: Path, out: Path) -> list[str]:
        return [
            "docker", "run", "--rm", "--name", name,
            "--network=none", "--read-only", "--user", "65534:65534",
            "--cap-drop=ALL", "--security-opt", "no-new-privileges",
            "--memory", f"{self._memory_mb}m", "--memory-swap", f"{self._memory_mb}m",
            "--cpus", str(self._cpus), "--pids-limit", str(self._pids_limit),
            "--tmpfs", "/tmp:rw,nosuid,size=256m",  # noqa: S108
            "--mount", f"type=bind,source={artifact_dir},target=/input,readonly",
            "--mount", f"type=bind,source={out},target=/output",
            "--entrypoint", "python", self._image,
            "-m", "app.audit.analysis.worker",
            "--dir", "/input", "--request", "/output/request.json", "--out", "/output/result.json",
        ]  # fmt: skip

    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult:
        out = Path(tempfile.mkdtemp(prefix="edml-analysis-out-"))
        out.chmod(0o777)  # the container's uid 65534 must write result.json here
        (out / "request.json").write_text(
            ReplayRequest(
                plan=plan, tolerance=tolerance, entity_columns=entity_columns
            ).model_dump_json(),
            encoding="utf-8",
        )
        name = f"edml-analysis-{uuid.uuid4().hex[:12]}"
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                self._command(name, artifact_dir.resolve(), out),
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)  # noqa: S603, S607
            return failed(plan, tolerance, f"the analysis container exceeded {self._timeout}s")
        except FileNotFoundError:
            return failed(plan, tolerance, "the `docker` command was not found")
        if done.returncode != 0 or not (out / "result.json").exists():
            if done.returncode == 137:
                return failed(plan, tolerance, "the analysis container ran out of memory")
            last = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "no output"
            return failed(plan, tolerance, f"the analysis container failed: {last[:200]}")
        return read_result(out / "result.json", plan, tolerance)
