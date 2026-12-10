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

## Amendment 2026-12-10: LightGBM and XGBoost

Added `lightgbm==4.7.0` and `xgboost-cpu==3.4.1`, plus Debian's `libgomp1`, which LightGBM's
wheel links against without bundling (XGBoost's and scikit-learn's bundle their own). Why now:
the Kaggle pilot (`docs/benchmark/kaggle-pilot.md`) found each imported by 24 of 30 real
notebooks, and their absence was the only blocker for 24 of them. The hooks already listed both
libraries (`hooks._PATCHABLE_PREFIXES`); the image never installed them, so that path had never
run. `xgboost-cpu` rather than `xgboost`: the same `import xgboost`, 5.5 MB against 54.9 MB,
without GPU kernels a GPU-less container cannot use. The image grew 1171 -> 1233 MB.

Posture unchanged: `--network=none`, read-only, non-root, `--cap-drop=ALL`, limits. The new
code is two more native libraries running under those flags, in the same container that
already runs the user's own code; it adds no capability the user's code did not have.
Verified by `tests/integration/test_docker_audit_boosting.py` (a planted bug CONFIRMED with
each library, corrected score within 0.006 of a truth computed in the image) and by a build
step that fits one model with each, because an import alone succeeds without `libgomp` until
the first fit. Not added: CatBoost (does not subclass scikit-learn's estimators, so the hooks'
class walk would not reach it without new work) and Optuna.

## Amendment 2026-12-10, second: Optuna

Added `optuna==5.1.0` (17 of the pilot's 30 notebooks import it), with its dependencies SQLAlchemy,
Alembic, Mako, MarkupSafe, PyYAML, colorlog and tqdm. SQLAlchemy and Alembic exist for Optuna's
optional on-disk studies; a notebook's default study is in memory, and the read-only rootfs plus
`--network=none` leave an on-disk or remote study nowhere to go. The image grew 1233 -> 1296 MB.
Measured, because a search multiplies fits: a 5-trial study raised the trace from 12 to 107
events and the capture from 790 to 794 KB -- only top-level calls are recorded, each as an
unfitted copy, and the shared training data is stored once by fingerprint. Verified by an Optuna
case in `tests/integration/test_docker_audit_boosting.py` (CONFIRMED, corrected score 0.0105 from
the truth) and by a build step that runs a 3-trial study.
