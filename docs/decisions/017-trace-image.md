# ADR-017 — A separate image for audit trace runs

**Status:** Accepted · 2026-12-04 · Extends ADR-005 and ADR-015

## Context
`edml audit --docker` is for code you did not write (ADR-015). The plan said to use "the existing sandbox image". That image installs only pandas, numpy, scikit-learn and pydantic, deliberately: its dependency list is a security control for the server's training path (ADR-005). A trace run needs more: `ipykernel` and `nbclient` to run notebooks, `imbalanced-learn` for resampling pipelines, and the notebook's data files.

## Options
1. **A separate `deploy/trace.Dockerfile`**: the sandbox image's contents plus the notebook libraries, with the same flags.
2. Add the notebook libraries to the existing sandbox image.

## Decision
Option 1.

## Why
- The server's training image keeps its minimal surface. A compromised training container still has no kernel machinery, and the image's build-time import check stays meaningful.
- The trace image runs *user* code by design, so it is the one that will accumulate libraries users need. Isolating that growth keeps it out of the server path.
- The cost is a second image to build and keep pinned. Both are pinned to the versions the local runner is tested against.

## Consequences
- **Same posture as ADR-005:** `--network=none`, read-only root filesystem, non-root user, `--cap-drop=ALL`, `no-new-privileges`, memory, CPU and pids limits, `tmpfs` for `/tmp`, container destroyed after the run. Loopback still exists under `--network=none`, which is all the kernel's ZeroMQ sockets need.
- **Mounts:** the notebook's directory is mounted **read-only** at `/input` (relative data paths keep working); `/output` is the only writable mount, and only JSON comes out of it.
- **The parent treats `/output` as hostile.** Size caps, schema validation, and no `pickle.load` (ADR-015, Rule 1).
- **Exposure to state:** everything in the notebook's directory is readable by the notebook. Auditing a notebook from a directory holding secrets is the user's decision; the CLI will print the mounted path.
- The runner uses the `docker` CLI, not the Docker SDK, so `pip install edml` does not need the SDK and the audit core stays free of `app.infrastructure`. The Docker socket remains root-equivalent on the host (`threat-model.md` §95).

## Revisit when
The kernel machinery or the user-library set diverges enough that one image cannot serve both script and notebook runs.
