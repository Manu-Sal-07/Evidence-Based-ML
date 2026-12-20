"""Parent-side: start the analysis worker and read its JSON answer.

No pickle here, by contract. The worker's output is parsed as hostile: size cap, strict
schema. If the worker cannot be started, times out, crashes or returns nonsense, the answer
is `unverifiable` with the reason, never an exception that aborts the audit and never a guess.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Literal, Protocol

import psutil
from pydantic import ValidationError

from app.audit.analysis.models import (
    FIDELITY_TOLERANCE,
    MAX_RESULT_BYTES,
    DescribeRequest,
    DescribeResult,
    InterveneRequest,
    InterveneResult,
    InterventionSpec,
    Measurement,
    ReplayRequest,
    ReplayResult,
)
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.trace.notebook_runner import kill_process_tree
from app.audit.trace.snapshot import SnapshotTooLarge, snapshot

Op = Literal["replay", "intervene", "describe"]


class AnalysisRunner(Protocol):
    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult: ...

    def intervene(self, artifact_dir: Path, request: InterveneRequest) -> InterveneResult: ...

    def describe(self, artifact_dir: Path, plan: ReconstructionPlan) -> DescribeResult: ...


def failed(plan: ReconstructionPlan, tolerance: float, reason: str) -> ReplayResult:
    return ReplayResult(
        status="unverifiable", claimed_score=plan.claimed_value, tolerance=tolerance, reason=reason
    )


def _all_unverifiable(request: InterveneRequest, reason: str) -> InterveneResult:
    groups = [request.specs] if request.mode == "combined" else [[s] for s in request.specs]
    return InterveneResult(
        measurements=[Measurement(specs=g, status="unverifiable", reason=reason) for g in groups]
    )


def _read_text(path: Path) -> str:
    if path.stat().st_size > MAX_RESULT_BYTES:
        raise ValueError("the analysis worker returned an implausibly large result")
    return path.read_text(encoding="utf-8")


def read_result(path: Path, plan: ReconstructionPlan, tolerance: float) -> ReplayResult:
    try:
        return ReplayResult.model_validate_json(_read_text(path))
    except (OSError, ValueError, ValidationError) as exc:
        detail = str(exc) if "large" in str(exc) else type(exc).__name__
        return failed(plan, tolerance, f"the analysis worker returned no valid result ({detail})")


def read_intervene_result(path: Path, request: InterveneRequest) -> InterveneResult:
    try:
        result = InterveneResult.model_validate_json(_read_text(path))
    except (OSError, ValueError, ValidationError) as exc:
        detail = str(exc) if "large" in str(exc) else type(exc).__name__
        return _all_unverifiable(
            request, f"the analysis worker returned no valid result ({detail})"
        )
    expected = 1 if request.mode == "combined" else len(request.specs)
    if len(result.measurements) != expected:
        return _all_unverifiable(
            request, "the analysis worker returned the wrong number of results"
        )
    return result


def read_describe_result(path: Path) -> DescribeResult:
    try:
        return DescribeResult.model_validate_json(_read_text(path))
    except (OSError, ValueError, ValidationError) as exc:
        return DescribeResult(
            reason=f"the analysis worker returned no valid result ({type(exc).__name__})"
        )


def _replay_request(
    plan: ReconstructionPlan, tolerance: float, entity_columns: list[str] | None
) -> str:
    return ReplayRequest(
        plan=plan, tolerance=tolerance, entity_columns=entity_columns
    ).model_dump_json()


class LocalAnalysisRunner:
    """A subprocess: your own code, your own machine (ADR-015, local mode)."""

    def __init__(self, *, timeout: int = 900) -> None:
        self._timeout = timeout

    def _run(self, op: Op, artifact_dir: Path, request_json: str) -> tuple[Path | None, str | None]:
        """Run the worker; return (result file, None) or (None, why not). The result file lives
        in a scratch dir that the caller must clean up via the returned path's parent."""
        scratch = Path(tempfile.mkdtemp(prefix="edml-analysis-"))
        request = scratch / "request.json"
        out = scratch / "result.json"
        request.write_text(request_json, encoding="utf-8")
        process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            [
                sys.executable, "-m", "app.audit.analysis.worker", "--op", op,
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
            return None, f"the analysis worker exceeded {self._timeout}s"
        if process.returncode != 0 or not out.exists():
            last = stderr.strip().splitlines()[-1] if stderr.strip() else "no output"
            return None, f"the analysis worker failed: {last[:200]}"
        return out, None

    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult:
        out, why = self._run(
            "replay", artifact_dir, _replay_request(plan, tolerance, entity_columns)
        )
        if out is None:
            return failed(plan, tolerance, why or "unknown")
        try:
            return read_result(out, plan, tolerance)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)

    def intervene(self, artifact_dir: Path, request: InterveneRequest) -> InterveneResult:
        out, why = self._run("intervene", artifact_dir, request.model_dump_json())
        if out is None:
            return _all_unverifiable(request, why or "unknown")
        try:
            return read_intervene_result(out, request)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)

    def describe(self, artifact_dir: Path, plan: ReconstructionPlan) -> DescribeResult:
        out, why = self._run("describe", artifact_dir, DescribeRequest(plan=plan).model_dump_json())
        if out is None:
            return DescribeResult(reason=why)
        try:
            return read_describe_result(out)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)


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
        root: Path | None = None,
    ) -> None:
        self._root = root
        #: Folders, relative to `root`, the trace had on sys.path besides the root itself (the
        #: target's own folder). Set by `DockerEnvironments` when it runs a trace.
        self.code_dirs: tuple[str, ...] = ()
        self._image = image
        self._memory_mb = memory_mb
        self._cpus = cpus
        self._pids_limit = pids_limit
        self._timeout = timeout

    def _command(
        self, name: str, artifact_dir: Path, out: Path, op: Op = "replay", repo: Path | None = None
    ) -> list[str]:
        # ADR-033: a capture may hold an instance of a class the repository defines, and
        # unpickling it imports that class, so the repository's code (never its data) is
        # mounted read-only, after the image's own /app on the path.
        code = []
        if repo is not None:
            dirs = ["/repo", *(f"/repo/{d}" for d in self.code_dirs if d not in ("", "."))]
            code = [
                "--mount", f"type=bind,source={repo},target=/repo,readonly",
                "--env", "PYTHONPATH=" + ":".join(["/app", *dirs]),
                "--env", "EDML_REPOSITORY_ROOT=/repo",
            ]  # fmt: skip
        return [
            "docker", "run", "--rm", "--name", name,
            "--network=none", "--read-only", "--user", "65534:65534",
            "--cap-drop=ALL", "--security-opt", "no-new-privileges",
            "--memory", f"{self._memory_mb}m", "--memory-swap", f"{self._memory_mb}m",
            "--cpus", str(self._cpus), "--pids-limit", str(self._pids_limit),
            "--tmpfs", "/tmp:rw,nosuid,size=256m",  # noqa: S108
            # Refitting a user's model may write beside it: CatBoost creates catboost_info/ in
            # the working directory by default, and the image's /app is read-only.
            "--workdir", "/tmp",  # noqa: S108
            "--mount", f"type=bind,source={artifact_dir},target=/input,readonly",
            "--mount", f"type=bind,source={out},target=/output",
            *code,
            "--entrypoint", "python", self._image,
            "-m", "app.audit.analysis.worker", "--op", op,
            "--dir", "/input", "--request", "/output/request.json", "--out", "/output/result.json",
        ]  # fmt: skip

    def _run(self, op: Op, artifact_dir: Path, request_json: str) -> tuple[Path | None, str | None]:
        out = Path(tempfile.mkdtemp(prefix="edml-analysis-out-"))
        out.chmod(0o777)  # the container's uid 65534 must write result.json here
        (out / "request.json").write_text(request_json, encoding="utf-8")
        name = f"edml-analysis-{uuid.uuid4().hex[:12]}"
        repo = None
        if self._root is not None:
            repo = Path(tempfile.mkdtemp(prefix="edml-code-")) / "repo"
            try:
                snapshot(self._root, repo, code_only=True)
            except SnapshotTooLarge as exc:
                shutil.rmtree(repo.parent, ignore_errors=True)
                return None, f"the repository's code could not be mounted: {exc}"
        try:
            try:
                done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    self._command(name, artifact_dir.resolve(), out, op, repo),
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)  # noqa: S603, S607
                return None, f"the analysis container exceeded {self._timeout}s"
            except FileNotFoundError:
                return None, "the `docker` command was not found"
            if done.returncode != 0 or not (out / "result.json").exists():
                if done.returncode == 137:
                    return None, "the analysis container ran out of memory"
                last = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "no output"
                return None, f"the analysis container failed: {last[:200]}"
            return out / "result.json", None
        finally:
            if repo is not None:
                shutil.rmtree(repo.parent, ignore_errors=True)

    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult:
        out, why = self._run(
            "replay", artifact_dir, _replay_request(plan, tolerance, entity_columns)
        )
        if out is None:
            return failed(plan, tolerance, why or "unknown")
        try:
            return read_result(out, plan, tolerance)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)

    def intervene(self, artifact_dir: Path, request: InterveneRequest) -> InterveneResult:
        out, why = self._run("intervene", artifact_dir, request.model_dump_json())
        if out is None:
            return _all_unverifiable(request, why or "unknown")
        try:
            return read_intervene_result(out, request)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)

    def describe(self, artifact_dir: Path, plan: ReconstructionPlan) -> DescribeResult:
        out, why = self._run("describe", artifact_dir, DescribeRequest(plan=plan).model_dump_json())
        if out is None:
            return DescribeResult(reason=why)
        try:
            return read_describe_result(out)
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)


__all__ = [
    "AnalysisRunner",
    "DockerAnalysisRunner",
    "InterventionSpec",
    "LocalAnalysisRunner",
    "read_intervene_result",
    "read_result",
]
