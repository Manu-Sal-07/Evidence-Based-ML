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

## Revisit when
Multi-tenant untrusted workloads at scale — then gVisor/Firecracker, or per-tenant node pools.
