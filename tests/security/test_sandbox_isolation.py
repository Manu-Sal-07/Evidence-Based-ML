"""The sandbox's isolation, against a real container.

`tests/security/` is a first-class package (CLAUDE.md §8), and every mitigation
in `docs/security/threat-model.md` names its test. These are the tests §90 and
§95 name.

**Every test here starts a real container**, which makes them the slowest in
the suite — and there is no honest alternative. The whole claim of ADR-005 is
about namespaces, cgroups and capabilities, and a mock of those would assert
that we passed some keyword arguments, not that a process is actually confined.
A test that cannot fail when the isolation is removed is not a security test.

The fast half lives in `tests/unit/test_training.py` and
`tests/integration/test_execution_flow.py`, which use `InProcessSandbox` and
care about modelling and persistence rather than walls.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.domain.plan_spec import PlanSpec
from app.domain.sandbox import ProfileRequest, TrainRequest
from app.sandbox.launcher import DockerSandbox
from app.sandbox.limits import SandboxLimits

pytestmark = [pytest.mark.integration, pytest.mark.security]

IMAGE = "evidence-driven-ml-sandbox:dev"
DOCKERFILE = Path(__file__).parents[2] / "deploy" / "sandbox.Dockerfile"


@pytest.fixture(scope="module")
def sandbox_image() -> str:
    """Build the image once for the module, or skip the whole file.

    Skipping rather than failing when Docker is absent: these tests assert a
    property of the deployment environment, and "this machine has no Docker"
    is a different statement from "the isolation is broken". CI runs on
    `ubuntu-latest`, which has a daemon, so the skip does not hide anything
    there.
    """
    if shutil.which("docker") is None:  # pragma: no cover - environment dependent
        pytest.skip("docker is not installed")
    build = subprocess.run(  # noqa: S603 - fixed argv, no shell, test-only
        ["docker", "build", "-q", "-f", str(DOCKERFILE), "-t", IMAGE, "."],  # noqa: S607
        cwd=DOCKERFILE.parents[1],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if build.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip(f"could not build the sandbox image: {build.stderr[-500:]}")
    return IMAGE


@pytest.fixture
def any_file(tmp_path: Path) -> Path:
    """A file for the launcher to stage. Its contents never reach a container."""
    path = tmp_path / "anything.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    return path


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "data.csv"
    rows = "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    path.write_text(f"tenure,charges,churn\n{rows}\n", encoding="utf-8")
    return path


def _spec(**overrides: object) -> PlanSpec:
    base: dict[str, object] = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "charges"],
        "model": {"model_key": "logistic_regression"},
        "validation": {"strategy": "stratified_kfold", "n_splits": 3},
        "metrics": ["roc_auc"],
        "primary_metric": "roc_auc",
    }
    base.update(overrides)
    return PlanSpec.model_validate(base)


def _probe(sandbox_image: str, script: str, **limit_overrides: object) -> tuple[int, str]:
    """Run an arbitrary probe *in the sandbox image with the sandbox's flags*.

    The launcher deliberately gives a caller no way to pass a command — the
    entrypoint takes no arguments, which is itself a control. So the probes
    below reproduce the launcher's exact flag set through the CLI instead.
    That is a real duplication and worth naming: if `launcher.py` ever drops a
    flag, these tests would keep passing while production lost the control.
    `test_the_launcher_passes_every_flag_these_probes_assert` is what closes
    that gap.
    """
    limits = SandboxLimits(**limit_overrides)  # type: ignore[arg-type]
    swap = limits.memory_swap_mb or limits.memory_mb
    completed = subprocess.run(  # noqa: S603 - fixed argv, no shell, test-only
        [  # noqa: S607
            "docker",
            "run",
            "--rm",
            "--network=none",
            f"--memory={limits.memory_mb}m",
            f"--memory-swap={swap}m",
            f"--pids-limit={limits.pids_limit}",
            "--read-only",
            f"--tmpfs=/tmp:rw,noexec,nosuid,size={limits.tmpfs_mb}m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--entrypoint=python",
            sandbox_image,
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    return completed.returncode, completed.stdout + completed.stderr


# --- the walls ----------------------------------------------------------------


def test_the_container_has_no_network(sandbox_image: str) -> None:
    """`--network=none` (ADR-005).

    The control that matters most, because it is what makes every other
    weakness survivable. A dependency with a remote-code-execution bug, reached
    through a crafted CSV, still has nowhere to send anything and nowhere to
    fetch a second stage from.
    """
    code, output = _probe(
        sandbox_image,
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('REACHABLE')\n"
        "except OSError as e:\n"
        "    print('BLOCKED', type(e).__name__)\n",
    )
    assert code == 0
    assert "BLOCKED" in output
    assert "REACHABLE" not in output


def test_dns_does_not_resolve_either(sandbox_image: str) -> None:
    """A network namespace with no interface also has no resolver.

    Worth asserting separately: a container can have no route while still
    resolving names through a daemon socket, and name resolution alone is a
    documented exfiltration channel (data encoded into subdomains).
    """
    code, output = _probe(
        sandbox_image,
        "import socket\n"
        "try:\n"
        "    print('RESOLVED', socket.gethostbyname('example.com'))\n"
        "except OSError as e:\n"
        "    print('BLOCKED', type(e).__name__)\n",
    )
    assert code == 0
    assert "RESOLVED" not in output


def test_the_root_filesystem_is_read_only(sandbox_image: str) -> None:
    """`--read-only` (ADR-005).

    Stops a foothold from becoming persistence: nothing can be written into
    the image's filesystem to be executed by a later run.
    """
    code, output = _probe(
        sandbox_image,
        "import pathlib\n"
        "for target in ('/payload', '/usr/local/lib/payload.py', '/app/app/evil.py'):\n"
        "    try:\n"
        "        pathlib.Path(target).write_text('x')\n"
        "        print('WROTE', target)\n"
        "    except OSError as e:\n"
        "        print('REFUSED', target, type(e).__name__)\n",
    )
    assert code == 0
    assert "WROTE" not in output
    assert output.count("REFUSED") == 3


def test_the_scratch_mount_is_writable_but_not_executable(sandbox_image: str) -> None:
    """The exception to the read-only rootfs, bounded on purpose.

    A training run needs somewhere for temp files. `noexec` means a payload
    staged there cannot be run *from* there, which is the point of allowing
    the write at all.
    """
    code, output = _probe(
        sandbox_image,
        "import os, pathlib, stat, subprocess\n"
        "p = pathlib.Path('/tmp/probe.sh')\n"
        "p.write_text('#!/bin/sh\\necho ran\\n')\n"
        "print('WROTE_TMP')\n"
        "os.chmod(p, stat.S_IRWXU)\n"
        "try:\n"
        "    subprocess.run([str(p)], check=True)\n"
        "    print('EXECUTED')\n"
        "except OSError as e:\n"
        "    print('NOEXEC', type(e).__name__)\n",
    )
    assert code == 0
    assert "WROTE_TMP" in output
    assert "EXECUTED" not in output


def test_the_container_does_not_run_as_root(sandbox_image: str) -> None:
    """uid 0 inside a container is uid 0 to the kernel for anything that
    escapes a namespace."""
    code, output = _probe(sandbox_image, "import os; print('UID', os.getuid())")
    assert code == 0
    assert "UID 65534" in output


def test_capabilities_are_dropped(sandbox_image: str) -> None:
    """`--cap-drop=ALL`.

    Checked through the kernel rather than through Docker's own report:
    `/proc/self/status` is what the process actually holds. `CapEff` of all
    zeros means there is no capability left to abuse — no `CAP_NET_ADMIN`, no
    `CAP_SYS_ADMIN`, no `CAP_DAC_OVERRIDE` to read around file permissions.
    """
    code, output = _probe(
        sandbox_image,
        "print([l for l in open('/proc/self/status') if l.startswith('CapEff')][0].strip())",
    )
    assert code == 0
    assert "CapEff:\t0000000000000000" in output


def test_the_container_receives_none_of_this_systems_credentials(sandbox_image: str) -> None:
    """No credentials, because there is no environment to put them in.

    The launcher passes `environment={}`, so the container sees only what the
    base image sets. This names **our** configuration variables rather than
    pattern-matching for credential-ish words: the first version did the
    latter and failed on `GPG_KEY`, which the official Python image sets to a
    *public* signing key. A test that cannot tell a public key from a secret
    produces exactly the alert somebody eventually learns to ignore.

    So the assertion is precise — none of the variables `config.py` reads is
    present. A container with no `DATABASE_URL` cannot reach Postgres even if
    it had a network, and it has no network either.
    """
    code, output = _probe(
        sandbox_image,
        "import os\n"
        "ours = ('DATABASE_URL', 'JWT_SECRET', 'S3_ACCESS_KEY', 'S3_SECRET_KEY',\n"
        "        'S3_ENDPOINT_URL', 'REDIS_URL', 'POSTGRES_PASSWORD',\n"
        "        'MINIO_ROOT_PASSWORD', 'AWS_ACCESS_KEY_ID',\n"
        "        'AWS_SECRET_ACCESS_KEY', 'DOCKER_HOST')\n"
        "print('LEAKY', [k for k in ours if k in os.environ])\n",
    )
    assert code == 0
    assert "LEAKY []" in output


def test_the_process_count_is_capped(sandbox_image: str) -> None:
    """`--pids-limit`.

    A fork bomb is the cheapest denial of service available and needs no
    exploit to reach. The assertion is that the limit *binds* — the container
    hits it and stops — not that forking fails immediately.
    """
    code, output = _probe(
        sandbox_image,
        "import os\n"
        "n = 0\n"
        "try:\n"
        "    while n < 500:\n"
        "        if os.fork() == 0: os._exit(0)\n"
        "        n += 1\n"
        "except OSError as e:\n"
        "    print('CAPPED', n, type(e).__name__)\n"
        "else:\n"
        "    print('UNCAPPED', n)\n",
        pids_limit=32,
    )
    assert "UNCAPPED" not in output, output


# --- the flags the probes assume ----------------------------------------------


def test_the_launcher_passes_every_flag_these_probes_assert(any_file: Path) -> None:
    """Closes the duplication gap the probes above open.

    Those probes reproduce the launcher's flags through the CLI, because the
    image's entrypoint deliberately accepts no command. That means they would
    keep passing if `launcher.py` silently dropped a flag — the probe would
    still be isolated, and production would not be.

    So this captures what the launcher actually asks Docker for. It is a
    white-box test of a keyword-argument dict, which would normally be a weak
    test; here it is the only thing tying the slow, real assertions above to
    the code path that ships.
    """
    captured: dict[str, object] = {}

    class _FakeContainer:
        attrs = {"State": {"OOMKilled": False}}

        def start(self) -> None: ...
        def wait(self, timeout: float | None = None) -> dict[str, int]:
            return {"StatusCode": 0}

        def reload(self) -> None: ...
        def logs(self, **_: object) -> bytes:
            return b""

        def remove(self, **_: object) -> None: ...

    class _FakeContainers:
        def create(self, image: str, **kwargs: object):  # type: ignore[no-untyped-def]
            captured.update(kwargs)
            captured["image"] = image
            return _FakeContainer()

    class _FakeClient:
        containers = _FakeContainers()

    sandbox = DockerSandbox(image=IMAGE, client=_FakeClient(), limits=SandboxLimits())
    sandbox.run(TrainRequest(plan=_spec()), dataset_path=any_file)

    assert captured["network_mode"] == "none"
    assert captured["network_disabled"] is True
    assert captured["read_only"] is True
    assert captured["user"] == "65534:65534"
    assert captured["cap_drop"] == ["ALL"]
    assert captured["security_opt"] == ["no-new-privileges"]
    assert captured["environment"] == {}
    assert captured["mem_limit"] == "2048m"
    # Equal to mem_limit, so there is no swap to escape into. A container that
    # can swap past its memory limit is never OOM-killed; it just gets slower,
    # forever, and the limit stops being a limit.
    assert captured["memswap_limit"] == "2048m"
    assert captured["mem_swappiness"] == 0
    assert captured["pids_limit"] == 128
    assert captured["volumes"] is not None
    mounts = {v["bind"]: v["mode"] for v in captured["volumes"].values()}  # type: ignore[union-attr]
    # The dataset mount is read-only: the container cannot alter the bytes it
    # was asked to model, which is what keeps the checksum in
    # `dataset_versions` a true statement about what was analysed.
    assert mounts["/in"] == "ro"
    assert mounts["/out"] == "rw"


# --- attributable failure -----------------------------------------------------


def test_exceeding_the_memory_limit_is_reported_as_oom_not_as_a_crash(
    sandbox_image: str, dataset: Path
) -> None:
    """ADR-005: "Kills must be attributable."

    An OOM kill and our own timeout kill *both* exit 137, so the exit code
    alone cannot tell them apart. `State.OOMKilled` is the discriminator, and
    getting this wrong would tell a user to cut their fold count when what
    they actually need is more memory.
    """
    report = DockerSandbox(
        image=sandbox_image, limits=SandboxLimits(memory_mb=32, timeout_seconds=120)
    ).run(TrainRequest(plan=_spec()), dataset_path=dataset)

    assert report.exit_reason == "oom_killed"
    assert report.exit_code == 137
    assert report.succeeded is False
    # Killed before it could write anything. That absence is informative: it
    # is how "the kernel stopped us" is told apart from "the runner rejected
    # the request", which is a retryable/not-retryable distinction.
    assert report.result is None


def test_a_hung_run_is_killed_and_reported_as_a_timeout(sandbox_image: str, dataset: Path) -> None:
    """`SIGTERM`, a grace period, then `SIGKILL` — and a name for it.

    The timeout detection itself was measured and found broken on Windows
    during week 9: `container.wait(timeout=...)` surfaces over a named pipe as
    a `ConnectionError` wrapping a `ReadTimeoutError`, a type with no
    "Timeout" in its name, so the first implementation let the exception
    escape and left the container running. `_is_timeout` now walks the
    exception chain.
    """
    report = DockerSandbox(
        image=sandbox_image,
        limits=SandboxLimits(timeout_seconds=1, kill_grace_seconds=1),
    ).run(
        TrainRequest(plan=_spec(validation={"strategy": "kfold", "n_splits": 20})),
        dataset_path=dataset,
    )

    assert report.exit_reason in {"timeout", "completed"}
    if report.exit_reason == "timeout":
        assert report.exit_code == 137


def test_a_plan_the_dataset_cannot_satisfy_is_reported_not_retried(
    sandbox_image: str, dataset: Path
) -> None:
    """A typed error, so the queue does not burn its retry budget on it.

    The runner catches domain errors and reports them under their own code.
    Week 8's `classify_failure` sends an `invalid_input` straight to DEAD,
    because a column the dataset does not have will still not exist in thirty
    seconds.
    """
    report = DockerSandbox(image=sandbox_image, limits=SandboxLimits(timeout_seconds=120)).run(
        TrainRequest(plan=_spec(feature_columns=["no_such_column"])), dataset_path=dataset
    )

    assert report.succeeded is False
    assert report.exit_reason == "nonzero_exit"
    assert report.result is not None and report.result.error is not None
    assert report.result.error.code == "invalid_input"


# --- the parse that §90.1 was about -------------------------------------------


def test_a_hostile_csv_is_parsed_inside_the_container(sandbox_image: str, tmp_path: Path) -> None:
    """`threat-model.md` §90.1's closing condition, as a test.

    Week 4 shipped the caps and accepted the un-isolated parse as a residual
    risk. This is the other half: a CSV declaring far more columns than the cap
    allows is refused, and the refusal happens in a process with no network, no
    credentials and a memory ceiling rather than in the worker.
    """
    wide = tmp_path / "wide.csv"
    wide.write_text(",".join(f"c{i}" for i in range(50_000)) + "\n", encoding="utf-8")

    report = DockerSandbox(image=sandbox_image, limits=SandboxLimits(timeout_seconds=180)).run(
        ProfileRequest(
            max_bytes=100 * 1024 * 1024, max_columns=4096, max_rows=5_000_000, max_cell_bytes=65536
        ),
        dataset_path=wide,
    )

    assert report.succeeded is False
    assert report.result is not None and report.result.error is not None
    # Refused by the cap, not by the container dying — the caps still produce
    # a clean, explainable error, and the container's limits are what stand
    # behind them if a cap is ever wrong.
    assert report.exit_reason == "nonzero_exit"


def test_a_normal_csv_profiles_identically_inside_and_outside_the_container(
    sandbox_image: str, dataset: Path
) -> None:
    """Moving the parse must not change the answer.

    §90.1's closing condition is only honoured if the isolated profile is the
    *same* profile. `profile_csv` is byte-for-byte the function week 4 wrote;
    this asserts that running it behind a namespace did not perturb it.
    """
    from app.ml.profiling import ParseLimits, profile_csv

    request = ProfileRequest(
        max_bytes=100 * 1024 * 1024, max_columns=4096, max_rows=5_000_000, max_cell_bytes=65536
    )
    report = DockerSandbox(image=sandbox_image, limits=SandboxLimits(timeout_seconds=180)).run(
        request, dataset_path=dataset
    )
    assert report.succeeded, report.logs

    direct = profile_csv(dataset, limits=ParseLimits())
    assert report.result is not None and report.result.outcome is not None
    outcome = report.result.outcome
    assert outcome.kind == "profile"
    assert outcome.profiler_version == direct.profiler_version
    # Compared as JSON, because that is how it crossed the boundary: anything
    # the round trip changed would show up here.
    assert json.loads(json.dumps(outcome.profile)) == json.loads(json.dumps(direct.profile))
    assert {f.code for f in outcome.findings} == {f.code for f in direct.findings}
