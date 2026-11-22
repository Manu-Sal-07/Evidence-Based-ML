# Phase 9 — The sandbox, the executor, and leakage-safe cross-validation

Revision notes compiled 2026-09-15, companion to phase 8 — see that file's header for
how this session differed from a live quiz (Sri wrote these answers first; they were
verified against the code rather than assumed correct). Format per `CLAUDE.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related questions.

---

## 1. Leakage-safe cross-validation: the `Pipeline` is built unfitted, inside the fold loop

**Concept.** Any transformer with learned parameters — a scaler's mean and variance, an
encoder's category vocabulary — must never see a row that will later be scored as
"unseen." Fit it on the full dataset before splitting, and the test fold's distribution
has already leaked into training; every cross-validation score comes back optimistic in
a way that won't survive real held-out data.

**Where it appears.** `src/app/ml/training.py`. `StandardScaler` lives inside a
`Pipeline` nested inside a `ColumnTransformer`
(`ColumnTransformer` built at line ~300–344); the fold loop (`run_plan`, around line
486–512) constructs a **new, unfitted** `Pipeline` object on every iteration and fits it
only on that fold's `X_train`. The function's own docstring states the invariant
directly: *"Everything here is fitted inside the fold... if the test fold's mean has
leaked into the training data, the score comes out [inflated]."* The comment at the
construction site is equally explicit: *"One `Pipeline` per fold, refitted from scratch.
Reusing a fitted preprocessor across folds is the leakage described in [the same
docstring]."*

**Interview answer.** "The `ColumnTransformer` — which wraps the `StandardScaler` and the
categorical encoder — is returned unfitted from its builder function specifically so the
caller has to put it in a `Pipeline` and fit that inside the fold loop. Every fold gets
its own freshly constructed `Pipeline`, fit only on that fold's training rows. If I fit
the scaler once before splitting, its mean and standard deviation would be computed over
rows the model is later scored against as if they were unseen — the cross-validation
score would be inflated, and the gap between reported and real performance wouldn't show
up until the model met genuinely new data. It matters more here than in a typical
project, because this system's whole purpose is catching exactly this class of
evaluation error in *other people's* experiments — if its own executor leaked, its
verdicts would be false while the product markets itself as the thing that catches
false verdicts."

**Common mistakes.**
- Believing `cross_val_score` protects against this automatically. It only does if the
  estimator passed to it is the full `Pipeline`, not a bare model with pre-scaled
  features — scaling before calling the CV function is the same bug in a different
  shape.
- Assuming leakage inflation is small. With even a modestly sized test fold, the
  train-set statistics start to visibly resemble the test set, and the effect compounds
  with every transformer that's fit globally (imputer, encoder, scaler all leaking
  independently).

**Related questions.** What's different about a *target*-derived transform, like a
target encoder, versus a feature-only transform like `StandardScaler`, for leakage risk?
(A target encoder is strictly higher risk — it directly encodes the label into the
feature, so fitting it outside the fold loop leaks the answer, not just the
distribution.)

---

## 2. Defense in depth against C-extension exploits in untrusted data

**Concept.** The sandbox isn't there to distrust this project's own Python — it's there
because `pandas.read_csv` and numpy's array machinery are, underneath, C code, and a
maliciously crafted CSV is a plausible vector for memory corruption in a parser that was
never designed to treat its input as hostile. No amount of reviewing the ML code changes
that; the mitigation has to sit at the process boundary.

**Where it appears — the image, `deploy/sandbox.Dockerfile`:**
- **Zero infrastructure packages.** Only `pandas==2.3.3`, `numpy==2.0.2`,
  `scikit-learn==1.9.1`, `pydantic==2.13.5` are installed — pinned exactly, not
  floating, because "same spec + same dataset bytes + same image = same numbers" is the
  reproducibility claim the whole evidence model depends on, and a silent scikit-learn
  point release moving a default would break that with nothing in the plan or the data
  to explain it. No SQLAlchemy, psycopg, boto3, redis, FastAPI, or Docker SDK — even
  full code execution inside the container has no client library to reach a database,
  object store, or the Docker socket with.
- **Minimal code surface.** Only `src/app/domain`, `src/app/ml`, `src/app/sandbox` are
  copied in; `api/`, `application/`, `infrastructure/`, `agents/`, `security/`,
  `worker/` are not present, so they cannot be imported regardless of what the container
  is tricked into running. The image build itself runs
  `python -c "import app.sandbox.runner"` — a forbidden import fails the **build**, not
  a runtime request.
- **Non-root, fixed entrypoint.** `USER 65534:65534` (`nobody`); `ENTRYPOINT
  ["python", "-m", "app.sandbox.runner"]` with no arguments ever passed — the runner
  reads its input/output paths from constants shared with the launcher, so there's no
  argv for a caller to influence.
- **Resource clamps.** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` are
  all pinned to `1`, alongside `n_jobs=1` in `ml/training.py` itself — these BLAS/OpenMP
  libraries read the *host's* core count rather than the container's cgroup limit, so
  without pinning them a single fit can spawn far more threads than `--cpus` allows and
  fight the host scheduler.

**Where it appears — the launcher, `src/app/sandbox/launcher.py`:** `network_mode="none"`,
`cap_drop=["ALL"]`, `security_opt=["no-new-privileges"]`, `read_only=True` rootfs, plus
memory and pids limits (`sandbox/limits.py`, default `pids_limit=128`).

**Interview answer.** "I'm not defending against my own Python — I'm defending against a
malicious CSV exploiting a memory-corruption bug in pandas or numpy's C extensions,
which is a real and not-fully-preventable class of vulnerability in any language that
shells out to native parsing code. So even in the worst case — an attacker actually
achieves code execution through a zero-day in the parser — they land in a container with
no network interface, no Linux capabilities, a read-only filesystem outside a small
scratch mount, no database or cloud client libraries installed at all, and code for
nothing outside `domain/`, `ml/`, and `sandbox/` even present to import. The dependency
list in the Dockerfile is documented as a security control, not a size optimization."

**Common mistakes.**
- Treating "we trust our own code" as the reason for sandboxing. The threat model is
  explicitly the opposite — trusted code, untrusted *data* flowing through third-party
  native parsers.
- Missing that pinned dependency versions are part of the *security* story too, not just
  reproducibility — a floating pandas version is also a floating, unreviewed attack
  surface.

**Related questions.** Why pin `n_jobs=1` in the training code *and* the environment
variables, rather than relying on just one? (Belt and braces — `n_jobs` controls
scikit-learn's own parallelism, but the BLAS/OpenMP libraries underneath it read thread
counts independently, so both have to be set or one path around the cap survives.)

---

## 3. What a hard worker kill leaks on the sandbox side — and the reaper gap

**Concept.** Phase 8's queue-level recovery (leases, the reaper) guarantees the *job*
gets reclaimed and re-run safely. It says nothing about cleaning up the side effects a
killed worker left running on the Docker host — that's this executor's responsibility,
and right now it has a real gap.

**Where it appears.** `src/app/sandbox/launcher.py` starts each container detached
(`detach=True`) and cleans it up in a `finally: container.remove(force=True)`; a
`kill -9` on the worker process skips that `finally` block entirely, so the container
keeps running on the Docker daemon — independent of the worker process — until whatever
it was doing finishes on its own. `src/app/application/execution.py::execute()` uses one
`tempfile.TemporaryDirectory` for the whole execution as a staging area; that too is
never cleaned up if the process dies before its context manager exits.

**The timeline (continuing phase 8's scenario, default `job_lease_seconds=90`):**

```
t=90   `kill -9 worker-1` while a gradient-boosting fit is running inside the container.
       The finally block never executes.
t=90+  the container keeps training on dockerd, orphaned from any tracking worker;
       the host staging directory is now unreachable — no cleanup code will ever run
       for it.
~180s  training finishes inside the container regardless; it exits on its own, but
       nothing calls `container.remove()`, so it sits on the host in Exited state.
```

**Why the database side recovers cleanly despite this.** `execute()` calls
`self._uow.commit()` exactly once, after every experiment for the execution has run —
never per-fold, never per-experiment. When the OS closes worker-1's dead connection,
Postgres rolls back everything uncommitted automatically; zero experiment or metric rows
exist for the interrupted run. When worker-2 (having claimed the reaped job) calls
`self._experiments.get_by_execution_and_plan(execution_id, plan_version_id)`, it gets
`None` and starts the execution from scratch — the same idempotency check that protects
against at-least-once job delivery in general also makes this specific crash safe to
resume from, with no special-casing needed for "resume after a kill."

**What's still a real gap.** The orphaned container and the leaked
`tempfile.TemporaryDirectory` are not cleaned up by anything today — they're a resource
leak on the Docker host, not a correctness bug (worker-2's results are still right), but
left unchecked they accumulate disk and container-table entries across every hard kill.
The fix that matches how the rest of the system handles this class of problem: a
periodic reaper — parallel to phase 8's lease reaper, but working against `docker ps -a`
and the staging directory root instead of the `jobs` table — that prunes stopped or
orphaned sandbox containers and stale scratch directories on a schedule.

**Interview answer.** "A hard kill during sandbox execution leaves two independent
things stale: the jobs-table row, which phase 8's lease and reaper mechanism already
handles safely, and the actual Docker container plus its staging directory on the host,
which nothing currently cleans up, because the cleanup code lives in a `finally` block
that `SIGKILL` never lets run. The database side is safe because the whole execution
commits once, at the end, in a single transaction, so a crash mid-run just means
Postgres rolled back nothing was ever partially written — worker-2's idempotency check
finds no experiment rows and starts clean. What's missing is a periodic sweep of
orphaned containers and stale scratch directories on the Docker host itself, independent
of the job queue's own recovery."

**Common mistakes.**
- Assuming the job-queue reaper (phase 8) also cleans up the sandbox's side effects. It
  only ever touches the `jobs` table; it has no knowledge of Docker or the filesystem.
- Assuming a leaked container is a correctness risk. It isn't, here — it's purely a
  resource-hygiene problem, because the database transaction boundary is what actually
  protects correctness, not container lifecycle management.

**Related questions.** Could the container itself be given a hard wall-clock timeout
independent of the worker's lease, so an orphaned one doesn't run indefinitely? (Worth
naming as the next layer if asked to extend this — today nothing caps how long an
orphaned container can keep running once its worker is gone.)
