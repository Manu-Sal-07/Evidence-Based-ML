# ADR-015 — Trust model per mode; capture artifacts are unpickled only inside a sandbox

**Status:** Accepted · 2026-11-23 · Extends ADR-005

## Context
The audit executes code the platform did not write (the notebook), then loads objects that code produced (fitted estimators, frames). Both are the main new security risk. A pickle produced by hostile code runs code when it is loaded, so loading one in the CLI or worker process would be remote code execution.

ADR-005's container (`--network=none`, read-only rootfs, non-root, `--cap-drop=ALL`, limits) is the strong isolation. But the MVP must also run as `pip install edml` with **no Docker**, on Windows and Linux. Process-level isolation on Windows is weak: no rlimits, no network namespace.

## Decision

**Rule 1: the capture artifact is only ever unpickled inside a sandbox.** The parent process (CLI, worker, MCP server) never calls `pickle.load`. There is a single loader, inside the runner. Intervention runs mount the artifact read-only in a fresh sandbox, and only JSON metrics come out. A test patches `pickle.load` in the parent and fails if it is ever called.

**Rule 2: the trust model is stated per mode.**

| Mode | Where user code runs | Isolation | Who it is for |
|---|---|---|---|
| Local CLI, Jupyter, MCP | User's machine, user's environment | Subprocess with a timeout | Auditing **your own** code |
| Local CLI `--docker` | Existing sandbox image | Container: no network, read-only FS, limits | Code you did **not** write |
| Server (after the gate) | Existing worker + sandbox | Container, as today | Teams |

Local mode's "sandbox" is a separate subprocess, not a security boundary. A hostile pickle there runs with the user's privileges. That is accepted and stated: the trust is the same as running the notebook yourself. Rule 1 still holds in local mode, because it keeps the *parent* clean and makes the Docker path a drop-in.

**Rule 3: Windows tracing mechanics.** Decided before the Week 1 spike, which tests them.
- Notebooks: no `sitecustomize`, no `PYTHONSTARTUP`. A hidden setup cell is prepended through nbclient (`import edml_trace; edml_trace.install()`) before any user cell. `install()` imports sklearn and patches it, so a later `from sklearn... import train_test_split` binds the patched function. This behaves the same on Windows and Linux.
- Scripts: `python -m edml.trace_runner script.py` installs the hooks, then runs the script with `runpy.run_path`.
- Timeouts: when the budget runs out, kill the kernel's **whole process tree** (`psutil`), not just the parent process.
- `--docker` on Windows means Linux containers through Docker Desktop/WSL2, using the existing sandbox image.
- **Fallback:** if hook injection is not reliable on Windows by the end of Week 1 day 2, develop Linux-first under WSL2 and move native Windows support to Week 4's packaging checks.

## Consequences
- `TraceRequest` and `InterventionRequest` join the typed sandbox protocol. The runner continues to treat its contents as hostile.
- Pickling can fail (lambdas, open files, GPU objects). Fallback: clone parameters with `get_params` and mark the affected steps UNVERIFIABLE.
- `psutil` becomes a dependency of the local runner only.
- An import-linter contract confines `pickle` loading to the runner module.

## Revisit when
Someone needs to audit untrusted notebooks without Docker (local mode would then need real isolation, not a disclaimer), or the Windows spike falls back to WSL2.
