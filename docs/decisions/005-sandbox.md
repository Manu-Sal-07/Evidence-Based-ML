# ADR-005 — Docker-per-run sandbox

**Status:** Accepted · 2026-09-06

## Context
After ADR-003 there is no LLM-generated code. Residual threats remain real: untrusted CSVs (decompression bombs, pathological parsing), pickle deserialisation during model persistence, memory exhaustion, runaway CPU, and any unexpected outbound network call from a dependency.

## Options
1. In-process execution with a timeout.
2. Subprocess + `setrlimit` + timeout + low-privilege user.
3. **One Docker container per experiment run.**

## Decision
Option 3, with option 2's limits applied inside it as belt-and-braces.

Flags: `--network=none`, `--memory`, `--memory-swap` equal to memory, `--cpus`, `--pids-limit`, `--read-only` rootfs with a small `tmpfs` at `/tmp`, non-root user, `--cap-drop=ALL`, default seccomp profile.

Option 1 is rejected outright: a 4 GB CSV OOM-kills the worker and takes every unrelated queued job with it. That is an availability bug, not only a security one.

## Why
Option 2 is arguably the proportionate answer given ADR-003, and that trade-off was weighed explicitly. Option 3 was chosen because OS fundamentals are a stated goal of this project, and container isolation makes namespaces, cgroups, capabilities and signal handling concrete rather than theoretical. The extra cost is roughly three days.

## Consequences
- **The worker needs access to the Docker socket, which is root-equivalent on the host.** Mitigation: the worker runs on the host rather than inside a container with `/var/run/docker.sock` mounted; a socket proxy restricting the API to `create/start/wait/logs/rm` is the production answer. This must be written down honestly rather than glossed over — being able to explain *why the sandbox's own control plane is the weak point* is a strong interview moment.
- Container start adds ~1–2s per run. Negligible against training time.
- I/O is via mounted paths: input dataset read-only in, results out. **No credentials, no environment secrets, no network.** The worker moves results to object storage.
- Kills must be attributable: `SIGTERM`, then `SIGKILL` after a grace period, and the exit reason (`OOMKilled`, `timeout`, `nonzero_exit`) is recorded in `experiment_runs.resource_usage`. "Failed" with no reason is useless to a user.

## Built in week 9 — what the decision actually cost, and what it caught

Recorded after implementation rather than left as a plan, because the gap
between the two is the interesting part.

**Container granularity landed at one per *experiment*, not per fold.** The
ADR says "per experiment run", which predates `experiment_runs` meaning folds.
Five folds of one plan are the same code on the same data — they are not
adversarial to each other — so per-fold containers would have bought
separation between things that do not need separating, at 5x the container
starts and 5x the CSV parse. Measured: ~1.7s end to end for a 5-fold logistic
regression on 400 rows, of which ~1.2s is container start.

**Three things were verified rather than assumed:**

- `--memory` alone is not a limit. Without `--memory-swap` set equal to it, a
  container that hits the ceiling starts swapping and runs indefinitely
  instead of being killed. `SandboxLimits` sets both, plus `mem_swappiness=0`.
- An OOM kill and a timeout kill **both exit 137**. `State.OOMKilled` is the
  only discriminator, and telling a user "timed out" when they exceeded a
  memory limit sends them to optimise the wrong thing.
- Timeout detection is transport-dependent. `container.wait(timeout=...)`
  raises `requests.ReadTimeout` over a Unix socket and a `ConnectionError`
  wrapping `urllib3`'s `ReadTimeoutError` over a Windows named pipe — a type
  with no "Timeout" in its name. The first implementation matched on the
  outermost type, let the exception escape, and left the container running. A
  timeout that is not detected is not a degraded timeout; it is none.

**The image is a security control, not a packaging detail.** It installs only
pandas, numpy, scikit-learn and pydantic, and copies only `domain/`, `ml/` and
`sandbox/`. There is no SQLAlchemy, no psycopg, no boto3, no Docker SDK — so a
compromised container has no database driver to connect with and no S3 client
to exfiltrate through, even if it had credentials and a network, which it has
neither of. The build fails if `app/sandbox/runner.py` acquires a forbidden
import, which makes the rule physical rather than advisory; an import-linter
contract catches the same thing faster in CI.

**Consequence not anticipated in the original decision:** the executor became
a *port*. `application/execution.py` is the use case that runs an experiment,
and `application/` may not import `infrastructure/` — so the launcher could
not be called directly without dragging the Docker SDK into the application
layer. The contract moved to `domain/sandbox.py` as `SandboxPort` and the
launcher became its adapter. Same correction as week 6's `PlannerPort` and
week 7's runner, caught the same way, by the same contract.

## Revisit when
Multi-tenant untrusted workloads at scale — then gVisor/Firecracker, or per-tenant node pools.
