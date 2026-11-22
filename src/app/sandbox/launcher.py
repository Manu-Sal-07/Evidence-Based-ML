"""The launcher: the process outside the container.

Named `launcher.py` rather than `docker.py`, and the Dockerfiles live in
`deploy/` rather than `docker/`. Both renames come from one real collision:
with `namespace_packages = true`, mypy resolved `import docker` to the
repository's own `docker/` **directory** and reported that the SDK "has no
attribute from_env". Runtime was never affected — Python 3 absolute imports
find the installed package — which is exactly what makes it worth avoiding: a
name collision that only the type checker sees is one somebody will spend an
afternoon on. The module rename is not strictly required now the directory is
gone; it stays because a module named after the library it imports is a trap
regardless.

Its whole job is to build a container that cannot do anything, put two files
in front of it, wait, and report precisely how it ended. Everything
interesting here is a flag, and every flag closes a specific hole.

**The honest weakness, stated where it will be read** (ADR-005 says it too,
and `threat-model.md` §95 records it as an accepted residual risk): this
module talks to the Docker socket, and the Docker socket is root-equivalent on
the host. A sandbox whose control plane can start a privileged container has
moved the trust boundary, not removed it. What makes that acceptable in V1 is
that the worker runs on the host rather than inside a container with the
socket bind-mounted, so the socket is not itself reachable from anything
sandboxed. The production answer is a socket proxy allowing only
`create/start/wait/logs/rm`. Being able to say why the sandbox's own control
plane is the weak point is worth more than pretending it is not.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from app.domain.errors import ServiceUnavailableError
from app.domain.sandbox import (
    DATA_FILENAME,
    REQUEST_FILENAME,
    RESULT_FILENAME,
    RequestEnvelope,
    ResultEnvelope,
    SandboxReport,
    SandboxRequest,
)
from app.infrastructure.logging import get_logger
from app.infrastructure.metrics import SANDBOX_RUN_DURATION_SECONDS, SANDBOX_RUNS_TOTAL
from app.sandbox.limits import SandboxLimits

_log = get_logger("app.sandbox.launcher")

#: Exit code for any process terminated by a signal: 128 + 9. Both an OOM kill
#: and our own timeout `SIGKILL` produce it, which is why `State.OOMKilled` —
#: not the exit code — is what distinguishes them. Reading the code alone
#: would report every timeout as an OOM and send every one of them to a retry
#: with a bigger memory limit that would not have helped.
_SIGKILL_EXIT = 137


class DockerSandbox:
    """The `SandboxPort` adapter: one request, one container, then destroyed."""

    def __init__(
        self,
        *,
        image: str,
        limits: SandboxLimits | None = None,
        client: Any | None = None,
        host_scratch_dir: str | None = None,
        daemon_scratch_dir: str | None = None,
    ) -> None:
        self._image = image
        self._limits = limits or SandboxLimits()
        self._client = client
        # The path *this process* writes staging files to. Named
        # `host_scratch_dir` (not e.g. `scratch_dir`) for continuity with
        # `config.py`'s `sandbox_scratch_dir` — the two only mean "the host"
        # literally when this process runs directly on the host, which is
        # the common case `daemon_scratch_dir` below is the exception to.
        self._scratch = host_scratch_dir
        # The same directory's path as the *Docker daemon* resolves it, for
        # building the bind-mount source below. Equal to `self._scratch`
        # unless this process is itself containerized with the daemon's
        # socket mounted in (Docker-outside-of-Docker) — see `config.py`'s
        # `sandbox_host_scratch_dir` for the full explanation of why a bind
        # mount needs two different path strings for one physical directory.
        self._daemon_scratch = daemon_scratch_dir or host_scratch_dir

    def _docker(self) -> Any:
        if self._client is None:
            import docker
            from docker.errors import DockerException

            try:
                self._client = docker.from_env()
            except DockerException as exc:
                # A dependency being down is a retryable condition, not a bug
                # in the request — and `classify_failure` in week 8's queue
                # reads exactly this type to decide that.
                raise ServiceUnavailableError("the Docker daemon is not reachable") from exc
        return self._client

    def run(self, request: SandboxRequest, *, dataset_path: Path) -> SandboxReport:
        """Stage the inputs, run the container, read the result back.

        The host scratch directory is created per run and removed afterwards,
        including on failure. A shared staging directory would let one run see
        another's dataset — which is the same tenant-isolation mistake as a
        shared temp file, reached by a different route.
        """
        client = self._docker()
        with tempfile.TemporaryDirectory(dir=self._scratch, prefix="sandbox-") as scratch:
            root = Path(scratch)
            input_dir, output_dir = root / "in", root / "out"
            input_dir.mkdir()
            output_dir.mkdir()
            # The sandbox process always runs as a fixed, unprivileged uid
            # (65534:65534 below) that has no relationship to whichever uid
            # *this* process runs as (root, for the worker) — so a directory
            # created with the ordinary default mode (0o755, owned by
            # whoever created it) denies it write access to the one place
            # ADR-005 designates for its output. Found running the real
            # sandbox against a bind-mounted `/out`, which — unlike a mount
            # backed by this process's native filesystem — actually enforces
            # the permission bits requested rather than exposing everything
            # as writable regardless of mode.
            output_dir.chmod(0o777)

            envelope = RequestEnvelope(request=request)
            (input_dir / REQUEST_FILENAME).write_text(envelope.model_dump_json(), encoding="utf-8")
            # Copied rather than mounted from wherever it happens to live: the
            # mount is read-only anyway, but copying means the container's view
            # is a directory containing exactly two files we put there, with no
            # path outside it reachable through a symlink or a `..`.
            shutil.copyfile(dataset_path, input_dir / DATA_FILENAME)

            mount_input, mount_output = self._mount_paths(root)
            report = self._run_container(client, output_dir, mount_input, mount_output)
            return report

    # --- internals ------------------------------------------------------------

    def _mount_paths(self, root: Path) -> tuple[str, str]:
        """The `/in` and `/out` bind-mount sources, as the Docker **daemon**
        must resolve them — which is not always the same string as this
        process's own path to the same directory.

        Equal to `root`'s own paths unless `daemon_scratch_dir` names a
        different prefix for the same physical directory: Docker-outside-of-
        Docker, where this process runs inside a container with the daemon's
        socket bind-mounted in, so a path it computes locally means nothing
        to the daemon, which resolves every mount source in *its own*
        filesystem view (almost always the real host's). `PurePosixPath`,
        not `Path`: the daemon always runs Linux containers, so the string it
        needs uses forward slashes regardless of what OS this process itself
        runs on.
        """
        # Bound to locals so the `is None` checks below actually narrow the
        # type for the `PurePosixPath` call — an extracted boolean reads
        # tidily and defeats narrowing, which mypy catches and a reader does
        # not.
        scratch, daemon = self._scratch, self._daemon_scratch
        if scratch is None or daemon is None or daemon == scratch:
            return str(root / "in"), str(root / "out")
        daemon_root = PurePosixPath(daemon) / root.name
        return str(daemon_root / "in"), str(daemon_root / "out")

    def _run_container(
        self,
        client: Any,
        output_dir: Path,
        mount_input: str,
        mount_output: str,
    ) -> SandboxReport:
        import time

        from docker.errors import APIError, ImageNotFound

        limits = self._limits
        started = time.monotonic()
        container = None
        try:
            container = client.containers.create(
                self._image,
                # No command: the image's entrypoint takes no arguments, so
                # there is no argument for a caller to influence. One less
                # thing that can be pointed somewhere unintended.
                detach=True,
                network_disabled=True,
                # Belt and braces with `network_disabled`. `network_mode=none`
                # is the flag ADR-005 names, and it removes the namespace
                # rather than merely leaving it unconfigured.
                network_mode="none",
                read_only=True,
                # Non-root, and specifically `nobody`. The rootfs is read-only
                # anyway, but uid 0 inside a container is uid 0 to the kernel
                # for anything that escapes a namespace.
                user="65534:65534",
                cap_drop=["ALL"],
                # Blocks setuid binaries and file capabilities from granting
                # anything, which is the usual next step after a foothold.
                security_opt=["no-new-privileges"],
                # ruff S108 flags "/tmp" as an insecure host temp path. It is
                # not one: this is a path *inside the container*, and the
                # whole point of the line is to give the read-only rootfs a
                # bounded, non-executable scratch area. `noexec` and `nosuid`
                # mean a payload staged there cannot be run from there.
                tmpfs={"/tmp": f"rw,noexec,nosuid,size={limits.tmpfs_mb}m"},  # noqa: S108
                volumes={
                    mount_input: {"bind": "/in", "mode": "ro"},
                    mount_output: {"bind": "/out", "mode": "rw"},
                },
                # No environment at all. Not "no secrets" — nothing. An empty
                # environment cannot leak a variable somebody adds later.
                environment={},
                **limits.as_docker_kwargs(),
            )
            container.start()

            exit_code, exit_reason = self._wait(container)
            logs = self._logs(container)
            duration = time.monotonic() - started

            result = self._read_result(output_dir)
            _log.info(
                "sandbox.finished",
                image=self._image,
                exit_reason=exit_reason,
                exit_code=exit_code,
                duration_seconds=round(duration, 3),
                has_result=result is not None,
            )
            SANDBOX_RUNS_TOTAL.labels(exit_reason=exit_reason).inc()
            SANDBOX_RUN_DURATION_SECONDS.observe(duration)
            return SandboxReport(
                exit_reason=exit_reason,
                exit_code=exit_code,
                duration_seconds=duration,
                result=result,
                logs=logs,
            )
        except ImageNotFound as exc:
            raise ServiceUnavailableError(
                f"the sandbox image {self._image!r} is not available; build it first"
            ) from exc
        except APIError as exc:
            raise ServiceUnavailableError("the Docker daemon refused the request") from exc
        finally:
            if container is not None:
                # `force=True` because a container that ignored SIGKILL is
                # still a container, and leaking them fills the host. Removal
                # failing is not worth losing the result over.
                try:
                    container.remove(force=True)
                except Exception:  # noqa: BLE001 - best effort cleanup
                    _log.warning("sandbox.remove_failed", image=self._image, exc_info=True)

    def _wait(self, container: Any) -> tuple[int, str]:
        """Wait for the container, killing it if it overruns.

        The two-stage stop is ADR-005's requirement and is what a container
        runtime does to us on a deploy: `SIGTERM`, a grace period, then
        `SIGKILL`. A process given no chance to exit cleanly cannot flush a
        partial result, and "timed out" and "vanished" become the same
        observation.
        """
        try:
            status = container.wait(timeout=self._limits.timeout_seconds)
            exit_code = int(status.get("StatusCode", -1))
        except Exception as exc:
            if not _is_timeout(exc):
                raise
            _log.warning("sandbox.timeout", timeout_seconds=self._limits.timeout_seconds)
            # `stop` is SIGTERM-then-SIGKILL with this grace period; it is not
            # a plain kill.
            container.stop(timeout=self._limits.kill_grace_seconds)
            return _SIGKILL_EXIT, "timeout"

        container.reload()
        state = container.attrs.get("State", {})
        if state.get("OOMKilled"):
            # The discriminator. Both this and a timeout exit 137, and telling
            # a user "timed out" when they actually exceeded a memory limit
            # sends them to optimise the wrong thing.
            return exit_code, "oom_killed"
        if exit_code == 0:
            return exit_code, "completed"
        return exit_code, "nonzero_exit"

    def _logs(self, container: Any) -> str:
        try:
            raw = container.logs(stdout=True, stderr=True)
        except Exception:  # noqa: BLE001 - logs are diagnostic, never load-bearing
            return ""
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        # Bounded: container output is attacker-influenced (it can contain
        # column names and cell values), and an unbounded string on a failure
        # path is a log-volume problem waiting for a hostile CSV.
        return text[-8192:]

    def _read_result(self, output_dir: Path) -> ResultEnvelope | None:
        """Parse the container's output as untrusted data.

        A container killed before it wrote anything leaves no file, which is a
        legitimate outcome rather than an error — the caller distinguishes it
        from a runner-reported failure, and that distinction drives the retry
        decision.
        """
        path = output_dir / RESULT_FILENAME
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _log.warning("sandbox.unreadable_result", path=str(path))
            return None
        try:
            return ResultEnvelope.model_validate(raw)
        except Exception:  # noqa: BLE001 - a malformed result is data, not a crash
            _log.warning("sandbox.invalid_result_schema")
            return None


#: Substrings that identify a timeout in an exception's type name or message.
#: Both spellings are needed: the type is `ReadTimeoutError`, the message says
#: "Read timed out".
_TIMEOUT_MARKERS = ("timeout", "timed out")


def _is_timeout(exc: BaseException) -> bool:
    """Whether waiting timed out — checked across the whole exception chain.

    **Measured, on Windows, and it would have shipped broken.** The first
    version of this matched only on the outermost exception's type name, which
    is correct on a Unix socket transport where `container.wait(timeout=...)`
    raises `requests.exceptions.ReadTimeout`. Over a Windows named pipe the
    same timeout arrives as a `ConnectionError` *wrapping* a
    `urllib3.exceptions.ReadTimeoutError` — a type name with no "Timeout" in
    it — so the check returned False, the exception escaped, and the container
    was left running with nothing to stop it. A timeout that is not detected
    is not a degraded timeout; it is no timeout at all.

    So this walks `__cause__` and `__context__` rather than inspecting one
    exception, and matches on names and messages rather than on classes. That
    is deliberately loose: the SDK's exception types are not stable across
    versions or transports, and matching one class would fail silently and
    identically the next time either changes.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        haystack = f"{type(current).__name__} {current}".lower()
        if any(marker in haystack for marker in _TIMEOUT_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False
