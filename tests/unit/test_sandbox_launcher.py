"""`DockerSandbox._mount_paths` — pure path arithmetic, no container involved.

Everything else in `DockerSandbox` needs a real container to mean anything
(see `tests/security/test_sandbox_isolation.py`'s own docstring on that), but
this one function is ordinary path computation and belongs with the fast
tests, not the slow ones.

This is the fix for a real bug caught running `docker-compose.prod.yml`
end to end: the worker there runs *inside* a container with the host's
Docker socket mounted in (Docker-outside-of-Docker), so a bind-mount source
computed from the worker's own filesystem view means nothing to the daemon,
which resolves every mount source in its own (the host's) view. Before this
fix, every sandboxed run failed immediately with `nonzero_exit` because the
sibling container's `/in` was empty.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from app.sandbox.launcher import DockerSandbox


def test_same_filesystem_view_needs_no_translation() -> None:
    """The common case: this process runs directly on the host (dev's
    `docker-compose.yml`), so the daemon sees exactly what this process
    wrote to.
    """
    sandbox = DockerSandbox(image="x", host_scratch_dir=None)

    root = Path("/tmp/sandbox-abc123")  # noqa: S108 - a literal path string, never created
    mount_input, mount_output = sandbox._mount_paths(root)

    assert mount_input == str(root / "in")
    assert mount_output == str(root / "out")


def test_configured_but_identical_scratch_dirs_need_no_translation() -> None:
    sandbox = DockerSandbox(image="x", host_scratch_dir="/scratch", daemon_scratch_dir="/scratch")

    root = Path("/scratch/sandbox-abc123")
    mount_input, mount_output = sandbox._mount_paths(root)

    assert mount_input == str(root / "in")
    assert mount_output == str(root / "out")


def test_docker_outside_of_docker_translates_the_shared_prefix() -> None:
    """The worker writes under `/scratch` (its own container's mount point)
    but the daemon must be told the host's path to that same bind-mounted
    directory — only the prefix differs; the generated temp-dir name is
    identical in both filesystem views because it is one physical directory.
    """
    sandbox = DockerSandbox(
        image="x",
        host_scratch_dir="/scratch",
        daemon_scratch_dir="/home/deploy/sandbox-scratch",
    )

    root = Path("/scratch/sandbox-abc123")
    mount_input, mount_output = sandbox._mount_paths(root)

    assert mount_input == str(PurePosixPath("/home/deploy/sandbox-scratch/sandbox-abc123/in"))
    assert mount_output == str(PurePosixPath("/home/deploy/sandbox-scratch/sandbox-abc123/out"))


def test_translated_path_always_uses_forward_slashes() -> None:
    """The daemon always runs Linux containers regardless of what OS the
    worker process itself runs on, so the mount source it's given must use
    `/`, not whatever `os.sep` the worker's own platform prefers.
    """
    sandbox = DockerSandbox(
        image="x",
        host_scratch_dir="/scratch",
        daemon_scratch_dir="/run/desktop/mnt/host/d/sandbox-scratch",
    )

    root = Path("/scratch/sandbox-xyz789")
    mount_input, _ = sandbox._mount_paths(root)

    assert "\\" not in mount_input
    assert mount_input == "/run/desktop/mnt/host/d/sandbox-scratch/sandbox-xyz789/in"
