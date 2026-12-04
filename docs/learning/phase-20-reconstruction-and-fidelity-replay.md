# Phase 20 — Reconstruction and fidelity replay (audit Week 2, step 3)

Model answers (sub-agent written; Sri has not answered yet). Read the code first, then compare.

What was built: `reconstruct/plan.py` (pure) turns a trace plus the claimed score into a `ReconstructionPlan`. `reconstruct/replay.py`, run by `analysis/worker.py`, unpickles the capture and re-runs the user's own pipeline unchanged. The score must land within 0.005 of the claim (`FIDELITY_TOLERANCE` in `analysis/models.py`), or the result is not `reproduced`. `analysis/runner.py` starts the worker locally or in Docker and parses its JSON as hostile.

---

## Q1. Why unpickle only inside the worker, and what stops someone importing pickle in plan.py?

**Concept.** `pickle.loads` executes arbitrary code. The capture was produced by user code, so unpickling it is running that code again. ADR-015 Rule 1: the parent never unpickles.

**Where.**
- `reconstruct/replay.py` (`CaptureItems`) is the only module that calls `pickle.loads`. It runs only from `analysis/worker.py`, in a subprocess (local mode) or the container (`--docker`).
- The parent reads only the JSON index and the worker's strict-schema JSON result (`analysis/runner.py: read_result`).
- `pyproject.toml` has the import-linter contract "parent-side audit modules never import pickle". It lists `inspect`, `trace.runner`, `trace.docker_runner`, `trace.model`, `analysis.runner`, `analysis.models` and `reconstruct.plan`. It forbids `pickle`, `dill`, `cloudpickle` and `joblib`. The contract is transitive, so an import chain that reaches pickle also breaks it.
- I proved the contract can fail by temporarily adding `import pickle` to `plan.py`. lint-imports reported `app.audit.reconstruct.plan -> pickle` as BROKEN. I then restored the file.

**Interview answer.** "A pickle is code, and the capture comes from the user's pipeline. So only a sandboxed worker opens it, and it hands back JSON that the parent validates. The rule is enforced by an import-linter contract in CI, not by convention. I checked it by injecting an import and watching the contract break."

**Common mistakes.**
- Saying "we trust the capture because we wrote the hooks". The hooks wrote it, but the objects inside came from user code.
- Having a contract that has never failed. That is a comment, not a test.
- Forgetting that the worker's output file is also untrusted. It is size-capped and `extra="forbid"`.

**Related.** `tests/security/test_audit_no_parent_unpickle.py`; ADR-015.

---

## Q2. A replay lands 0.0123 from the claimed score. What happens to structural interventions, and why not proceed with a warning?

**Concept.** Fidelity gate. The audit measures a delta by comparing a fixed replay against a corrected replay. If the unchanged replay does not reproduce the user's number, the delta is measured on a different pipeline from the one the user ran.

**Where.**
- `replay()` returns `status="diverged"` when `abs_diff > tolerance`, with the reason "the unchanged replay scored X, d from the claimed Y".
- `ReplayResult.structural_interventions_allowed` is `status == "reproduced"` only, so "diverged" and "unverifiable" both block them.
- ADR-014: outside 0.005 means UNVERIFIABLE.
- `test_every_fixture_reproduces_its_claimed_score_within_tolerance` shows all six fixtures at `reproduced`.

**Interview answer.** "0.0123 is more than twice the tolerance. At that point I can't say whether a measured drop comes from the bug or from my reconstruction being wrong. A warning invites the reader to trust a number I can't defend, so the intervention is marked UNVERIFIABLE with the reason. A tool that challenges results can't ship unverified evidence."

**Common mistakes.**
- Treating the 0.005 as a precision nicety. It is the reconstruction's evidence threshold, set well above the run-to-run noise of seeded fixtures.
- Widening the tolerance until a failing notebook passes.
- Confusing "diverged" (replayed and missed) with "unverifiable" (could not replay at all: no claim, search score, missing capture item). Both block, for different reasons.

**Related.** `plan.py` returns unverifiable for no claim, a `search:` claim, no split, or a cv call whose mean is not the claim.

---

## Q3. The trace.Dockerfile build failed on an import check after adding the worker. What was missing, and why fail the build?

**Concept.** Fail early at the cheapest, most deterministic point.

**Where.**
- `deploy/trace.Dockerfile` copies only chosen packages. The last `RUN python -c "import ... app.audit.analysis.worker"` imports the entry points.
- `worker` imports `reconstruct.replay`, which imports `reconstruct.plan`, which imports `app.audit.inspect.structural`. `inspect` had not been copied into the image, so the import raised `ModuleNotFoundError`.
- Fix: `COPY src/app/audit/inspect` (it is pure and parent-safe). The same layer also needed `analysis` and `reconstruct`.

**Interview answer.** "The image copies only the packages it needs, so a transitive import can be missing. The build-time import check caught that `plan.py` pulls in `inspect`. Without it, the failure appears at audit time, on a user's machine, as a container that runs, exits non-zero and turns into 'unverifiable'. That would look like a problem with the user's notebook. Failing at build time makes it a developer error."

**Common mistakes.**
- Assuming local tests cover the image. Locally the whole `app` package is importable, so the missing copy never shows up.
- Splitting `plan.py` to avoid the copy. That was possible, but `inspect` is pure and parent-safe, so copying it is simpler.

---

## Q4 (spaced, Phase 18). Why is exit code 137 treated as OOM, and what if the in-container watchdog hangs?

**Concept.** 137 = 128 + 9 (SIGKILL). The kernel OOM killer sends SIGKILL, and so does `docker kill`.

**Where.**
- `docker_runner.py: _run_container` maps `returncode == 137` to "ran out of memory". `DockerAnalysisRunner.replay` does the same.
- Caveat: 137 is also what a manual kill produces, so "OOM" is the most likely cause, not a proof.
- The in-container watchdog bounds the trace with `total_timeout`. If it hangs too (frozen interpreter, stuck in native code), the outer `subprocess.run` uses `timeout = total_timeout + kill_grace_seconds` (default 30s extra). When that expires, the runner calls `docker rm -f <name>` and returns a synthetic timed-out result. Containers get unique names (`edml-trace-<uuid>`) so the right one is killed.

**Interview answer.** "Exit 137 is SIGKILL, and under a memory limit that is almost always the OOM killer. The in-container timeout isn't the last line of defence, because the thing enforcing it could itself be stuck. The host waits the budget plus a grace period, then force-removes the container by name."

**Common mistakes.**
- Trusting only the inner timeout.
- Killing the `docker run` client process. That does not stop the container.
- Calling 137 proof of OOM.

---

## Q5 (spaced, Phase 14). Why is the `agent_runs` ledger deliberately not idempotent?

**Concept.** Idempotency protects effects from duplicate delivery. A ledger records the paid attempts that actually happened.

**Where.** `docs/learning/phase-14-cost-usage-and-audit.md` §1. The queue is at-least-once. If worker 1 loses its lease mid-LLM-call and the job is redelivered, worker 2 repeats the call. Both calls cost tokens. Both rows belong in `agent_runs`, one with `LEASE_LOST`. Domain state such as `executions` is guarded by `idempotency_key = "execute:{plan_version_id}"`.

**Interview answer.** "A unique constraint on the ledger would hide the cost of the retry, so billing would undercount. The domain write is idempotent, so the redelivery changes nothing there. The ledger is append-only, one row per node execution, in its own transaction."

**Common mistakes.**
- Adding a unique key "for safety" and silently dropping costed attempts.
- Writing the ledger row in the same transaction as the domain change. If that transaction rolls back, the paid attempt vanishes.

---

## Related questions for later

- Why does the worker return `unverifiable` on any exception instead of raising?
- Holdout replay refits post-split steps on train only. Why would refitting on all data be wrong?
- What would make `status="reproduced"` a false assurance? (A bug that both the original and the replay share, such as fitting before the split. The replay verifies fidelity to the user's number, not correctness of the pipeline. That is the job of the interventions in Week 3.)
