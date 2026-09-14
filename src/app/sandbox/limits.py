"""The resource budget, as a value object.

Separate from the launcher so the numbers can be reviewed, defaulted and
tested without a Docker daemon anywhere nearby — and so that "what are this
system's limits" is a question with a file for an answer rather than a grep
for keyword arguments.

Every field below is a control from ADR-005, and each one closes a specific
failure rather than being defence-in-general.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxLimits:
    """What one container is allowed to consume.

    The defaults are deliberately modest. A limit that is never reached
    teaches nothing and protects nothing; these are sized for the tabular
    datasets this system accepts (100 MB cap on upload) with real headroom,
    and a plan that exceeds them is a plan that should be refused rather than
    quietly given a bigger machine.
    """

    #: Hard memory ceiling. The single most important limit here: it is what
    #: turns "a pandas allocation bug OOM-kills the worker and takes every
    #: unrelated queued job with it" into "one container died and one job
    #: failed with a reason". ADR-005 rejects in-process execution on exactly
    #: this ground — it is an availability control before it is a security one.
    memory_mb: int = 2048

    #: Set equal to `memory_mb` on purpose, and this is the part people miss.
    #: Docker's `--memory-swap` is the combined memory+swap total, so leaving
    #: it unset lets a container that hits its memory limit start swapping and
    #: keep running — slowly, indefinitely, never OOM-killed. Equal values
    #: mean zero swap, so the ceiling is real and failure is prompt.
    memory_swap_mb: int | None = None

    #: CPU quota via cgroups, as a fraction of one core. Not a security
    #: boundary — a busy loop is throttled, not stopped — but it keeps one
    #: experiment from starving the worker and everything else on the host.
    cpus: float = 2.0

    #: Caps process and thread creation. A fork bomb is the cheapest denial of
    #: service there is and needs no exploit to reach: it is a `while True:
    #: os.fork()` away. Also a useful backstop against a library that ignores
    #: `n_jobs=1` and spawns one worker per host core.
    pids_limit: int = 128

    #: Writable scratch, since the rootfs is read-only. Small: a training run
    #: needs somewhere for temp files, not somewhere to stage a payload.
    tmpfs_mb: int = 256

    #: Wall-clock ceiling. `SIGTERM` first, then `SIGKILL` after the grace
    #: period — ADR-005 requires the kill be attributable, and a process given
    #: a chance to exit cleanly is the difference between "timed out" and
    #: "vanished".
    timeout_seconds: int = 900
    kill_grace_seconds: int = 10

    def as_docker_kwargs(self) -> dict[str, object]:
        """Translate into the Docker SDK's argument names.

        Kept here rather than in the launcher so the flags sit beside the
        reasoning for them. `mem_swappiness=0` is belt and braces alongside
        the equal swap total: even where the runtime would permit swap, this
        asks the kernel not to use it.
        """
        swap = self.memory_swap_mb if self.memory_swap_mb is not None else self.memory_mb
        return {
            "mem_limit": f"{self.memory_mb}m",
            "memswap_limit": f"{swap}m",
            "mem_swappiness": 0,
            "nano_cpus": int(self.cpus * 1e9),
            "pids_limit": self.pids_limit,
        }
