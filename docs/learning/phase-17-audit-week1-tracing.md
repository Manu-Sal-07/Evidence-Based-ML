# Phase 17 — Audit pivot, Week 1: tracing hooks, killing process trees, finding the claimed score

> **MODEL ANSWERS written by a sub-agent at Sri's request; Sri has not yet attempted these. Read, then self-test by covering the answer.**

Companion to the Week 1 quiz (2026-12-04). Format per `CLAUDE.md` §11: Concept → Where it appears → Interview answer → Common mistakes → Related questions. Questions 1–3 are about Week 1; 4–5 are spaced repetition from phases 8 and 12.5.

---

## 1. Why patching only `cls.__dict__` missed `TransformerMixin.fit_transform`

**Concept.** A Python method is stored on the class that *defines* it, not on every class that can call it. `cls.__dict__` lists only what `cls` itself defines; an inherited method lives on a base class and is found at call time by walking the MRO (method resolution order). A monkeypatch that looks only at `cls.__dict__` silently skips every inherited method — no error, the method just never gets wrapped.

**Where it appears.** `src/app/audit/trace/hooks.py`. `StandardScaler` and `SelectKBest` do not define `fit_transform`; they inherit it from `sklearn.base.TransformerMixin`. imblearn samplers likewise inherit `fit_resample` from `BaseSampler`. The first version of `install()` called `_patch_attr(cls, method, ...)`, which reads `owner.__dict__`, so those calls were never traced. The fix is `_patch_defining_class` (line 362): walk `cls.__mro__`, find the first owner whose `__dict__` has the method, and patch *that* owner once. The `_PATCHABLE_PREFIXES` guard (line 359) restricts this to sklearn/xgboost/lightgbm/imblearn modules so it never patches `object` or the user's own classes. It is wired in at line 433. The test that caught it, `test_the_fit_before_split_fixture_shows_full_data_fits_preceding_the_split` in `tests/unit/test_trace_hooks.py`, expects `["StandardScaler", "SelectKBest"]` as depth-0 `fit_transform` events on all 300 rows, before `train_test_split`.

**Which week-2 check goes blind.** The structural check "transformer fitted on all rows before the split" (`02 transition MVP plan.md`, Checks table, Code group; Week 2 "Structural checks"). It works by reading the trace: a `fit_transform` event at depth 0, with the full row count, whose `seq` is lower than the `train_test_split` event. With the bug, the trace for `fit_before_split` has no `fit_transform` events at all, so the check reports "nothing fitted before the split" for exactly the notebook it exists to catch. The same would happen to the resampling check, because `fit_resample` was also inherited. The failure is the dangerous kind: a false negative on the headline bug, with the clean notebook still passing, so nothing looks wrong.

**Interview answer.** "I hook estimators by wrapping their methods in place. My first version only wrapped methods in each class's own `__dict__`, but `fit_transform` on a scaler is inherited from `TransformerMixin`, so it was never traced, and my 'fit before split' check would have found nothing on the very notebook it targets. I now walk the MRO and patch the class that actually defines the method, once, restricted to library modules. A test that asserts the scaler and selector appear as full-data fits before the split pins it."

**Common mistakes.** Reading "all hooks installed, no error" as "all calls traced" — a missed patch raises nothing. Patching `object` or a mixin that user classes also inherit from (the module-prefix guard prevents this). Patching descriptors: sklearn's `available_if` entries are not plain functions, and replacing one makes `hasattr(pipe, "predict_proba")` lie, so `_patch_attr` skips anything `inspect.isfunction` rejects. Forgetting that `type(self).__name__` in the event still reports the real subclass even when the wrapper sits on the base.

**Related questions.** "Your hook patches `TransformerMixin.fit_transform`. A user's own transformer subclass overrides `fit_transform`. Is it traced?" (No — its `__dict__` has the method and its module isn't in `_PATCHABLE_PREFIXES`; the inner `fit` and `transform` calls still are, at depth 1.) "How would you notice a hook gap on a library you've never seen?" (The plan's risk table: log unhooked estimator classes.)

---

## 2. `kill_process_tree` takes a `psutil.Process`, not a pid — the pid-reuse bug

**Concept.** A pid names a process only while that process is alive. Once it exits the OS may hand the same number to an unrelated new process. Code that remembers a bare pid and acts on it later can act on a stranger. `psutil.Process.is_running()` guards this: it compares the pid *and* the process creation time, so a recycled pid is reported as "not the process I meant".

**Where it appears.** `src/app/audit/trace/notebook_runner.py`. `kill_process_tree(root: psutil.Process)` (line 62) opens with `if not root.is_running(): return` (line 72); the docstring above it (lines ~63–70) states the reason. The runner builds the object once, right after the kernel starts (`kernel_proc = psutil.Process(pid)`, line 141), and passes the *object* to both the watchdog and the `finally` cleanup. Victims are collected children-first (`root.children(recursive=True)`, then `root`), because on Windows killing a parent does not kill its children and a parent could otherwise respawn them between two steps.

**The timeline of the bug.** The first draft passed `kernel_pid: int` around.
1. `t=0` Kernel starts as pid 4242. We store `4242`.
2. `t=3s` The notebook finishes normally; the `with client.setup_kernel()` block exits and the kernel shuts down. Pid 4242 is now free.
3. `t=3.1s` The OS (Windows recycles pids aggressively) starts some unrelated process and gives it pid 4242 — an editor, a build, another user's job.
4. `t=3.2s` Our `finally` block runs `kill_process_tree(4242)` "to be sure nothing is left". `psutil.Process(4242)` now resolves to the stranger, and we kill it and all its children.
The window is small, but the cleanup runs on *every* exit path, including the common successful one, which is exactly when the pid is most likely already gone. With a stored `Process` object, step 4 is `is_running()` → creation time differs → return. Nothing is killed.

**Interview answer.** "A pid is only a stable identifier while the process is alive. My cleanup runs after the kernel has already exited, so by then that number could belong to something else, and killing it would take down an unrelated process. I hold a `psutil.Process` captured at start and check `is_running()`, which also compares creation time, so a recycled pid is left alone. It's the same family as a stale lease or a stale lock: the reference outlives the thing it referred to."

**Common mistakes.** Calling it cosmetic because "pids rarely repeat" — the exposure is every normal run, and Windows reuses quickly. Believing `psutil.Process(pid)` itself validates anything (it binds to whatever owns the pid *now*). Killing only the kernel: `test_the_total_budget_kills_the_kernel_and_its_children` spawns a grandchild that sleeps 600s and asserts `not psutil.pid_exists(child_pid)` after the timeout. Not waiting afterwards (`psutil.wait_procs`, line ~80), which can let the next step race a dying process.

**Related questions.** "On Linux you'd use a process group instead. What does `killpg` fix and what still escapes?" (Children that call `setsid`/daemonise leave the group; `psutil` tree-walking catches descendants by parentage, not group.) "Why is the watchdog a `threading.Timer` and not a cell timeout?" (Many individually fine cells can still exceed any sane total; `cell_timeout` bounds one cell, the timer bounds the run.)

---

## 3. `identify_claimed_score`: what gets picked when a train score is printed after the test score

**Concept.** The "claimed score" is not in the code anywhere; it is the number the author *reported*. The tool can only infer it from two weak signals — what was scored (the trace) and what was shown (stdout). Combining them gives a ranked guess with an honest confidence label, and the product must say when it is guessing.

**Where it appears.** `src/app/audit/trace/model.py`, `identify_claimed_score` (line 82). `_candidates` collects top-level (`depth == 0`) metric calls and cross-validation means; metrics computed inside library calls are plumbing, not claims. Then (lines 93–99) it walks the candidates **last to first** and returns the first whose value is within `_PRINTED_TOLERANCE` (0.005, line 21) of any float found in stdout, labelled `source="printed"`. If nothing printed matches, it returns the last candidate labelled `source="traced"`. All other candidates go in `alternatives`.

**The scenario.** A notebook prints `test AUC: 0.78` then `train AUC: 0.99`, both from top-level `roc_auc_score` calls, both printed. Walking last-to-first, `0.99` matches printed output first, so the tool picks `0.99`, `source="printed"`, with `0.78` in `alternatives`. That is the *wrong* number: a train score is not what anyone claims. The heuristic cannot tell them apart, because both are printed and both are scored. Honest consequences: the claimed score is pre-filled, not decided — the plan has the CLI show it and ask the user to confirm, and `alternatives` exists so it can say "I picked 0.99, but 0.78 was also scored and printed". A later refinement would use trace structure (a score on rows that were *also* fitted on is a train score) — not built, so do not claim it.

**Why `traced` is weaker than `printed`.** A printed match means two independent channels agree: the run computed this number *and* the author put it in front of a reader. A traced-only number is something computed that nobody displayed — a scratch metric, a sanity check, a score in a helper function — so it may simply not be the claim. Hence `traced` should lower confidence in the report; and when there are no candidates at all, the function returns `None` so the tool asks rather than invents (`test_nothing_scored_means_no_guess`).

**Interview answer.** "I infer the claimed score from two signals: top-level scored results from the trace, and the numbers the notebook printed. If a scored value matches something printed, I take the last such one and call it 'printed'; if nothing printed matches I take the last scored value and call it 'traced', which is weaker because nobody displayed it. It's a heuristic — a train score printed after a test score would win — so the CLI confirms it with the user and the report lists the alternatives, rather than treating the guess as a fact."

**Common mistakes.** Treating the heuristic as ground truth because all six fixtures pass; they print one canonical `ROC AUC:` line, so the test shows the mechanism works, not that it generalises. Matching on exact float equality (printed numbers are rounded; the tolerance is why). Counting depth-1 metrics, which would make every library-internal score a candidate. Choosing the *first* match "because the test score comes first" — equally arbitrary, and wrong for notebooks that end on the final number.

**Related questions.** "What if the notebook prints only a rounded percentage, `91%`?" (`_NUMBER` needs a decimal point and would miss it — the fallback is `traced`.) "Which `PipelineTrace` field tells the report how much to trust the number?" (`claimed_score.source`.)

---

## 4. (Phase 8, spaced repetition) A 90-second LLM call against a lease — does it expire?

**Concept.** A lease is "I own this job until time T, unless I renew." It is lost to a worker that *stops renewing*, not to a worker that is *busy*. Renewal is a separate thread (the heartbeat), so a slow call that merely waits does not stop it.

**Where it appears.** `src/app/worker/loop.py`: `lease_seconds: int = 90` and `heartbeat_interval_seconds: float = 30.0` (lines 66–67); `_run` wraps the handler in `with heartbeating(...)` (line 186). The heartbeat is `src/app/worker/heartbeat.py`: its own thread, its own SQLAlchemy session and connection, one tiny `UPDATE` per interval. `docs/learning/phase-08-queue-and-worker.md` §2 explains the reaper and what a hard kill leaks.

**The answer to the scenario.** As asked (90s call, 30s lease): the lease does **not** expire *because the call is slow*. The LLM call is network I/O, which releases the GIL while waiting, so the heartbeat thread keeps waking, issuing its `UPDATE`, and pushing `lease_expires_at` forward. The reaper (`reap_expired_leases`, `loop.py` ~line 276) matches only rows whose lease has actually run out, so it finds nothing. Two caveats worth saying aloud. First, the shipped numbers are a 90s lease renewed every 30s, so a lease shorter than the heartbeat interval would be a configuration bug, expiring between beats however healthy the process is. The lease must comfortably exceed the interval; here it takes three missed beats to lose it. Second, what *does* lose a lease is a **frozen process**: a SIGKILL, a host that stops, or a long call inside a C extension that never releases the GIL (the `heartbeat.py` docstring flags pandas/sklearn as a real possibility, "not measured under real training load"). Then no renewals arrive, the lease lapses, and the reaper re-queues the job.

**Interview answer.** "A lease expires when the owner stops heartbeating, not when it's slow. My heartbeat runs on its own thread with its own DB connection, and a network wait like an LLM call releases the GIL, so it keeps renewing for the whole 90 seconds. What really loses a lease is a frozen or dead process — a kill, a hung host, or a C extension holding the GIL — and for that I rely on the reaper plus idempotent handlers, because the job will then run at least twice."

**Common mistakes.** Believing "slow call → missed heartbeat" (this is the Gap recorded in `CLAUDE.md` §2: confusing a slow call with a frozen process). Sharing the handler's session with the heartbeat: its commit would commit the handler's half-finished transaction. Setting lease ≤ interval. Assuming the lease prevents duplicate work — it narrows it; it does not make it impossible, which is why handlers are idempotent.

**Related questions.** "The worker is frozen for 100 seconds, the reaper re-queues the job, a second worker finishes, then the first wakes up and writes. What stops the stale write?" (Owner-guarded writes — the phase 8 notes.)

---

## 5. (Phase 12.5, spaced repetition) Recall 1.000 and no caller — what test catches the seam?

**Concept.** Two components can each be correct and the *connection* between them untested. The detectors had a measured recall of 1.000 (week 5), and the gate worked when handed findings, yet nothing in `src/` ever invoked them, so production reported `critical: 0` for every dataset.

**Where it appears.** `docs/learning/phase-12-observability-deploy-and-the-leakage-gap.md` §2 ("Why `test_golden_path.py` didn't catch leakage detection being unwired"). `tests/acceptance/test_golden_path.py` called `LeakageService.detect()` by hand as setup. The fix was the `detect_leakage` job, and the test that closes the seam is `tests/integration/test_leakage_wiring.py`.

**The test that catches it.** One that enters through the **production entrypoint** and asserts the downstream effect through the **real dispatch mechanism**, with no hand-called internals: upload a dataset with a planted leak via `POST /datasets` → assert a `detect_leakage` job is enqueued → run the worker's real handler on it → assert `dataset_findings` contains the critical finding and that the graph job was chained in the same transaction. If any link is missing, the test fails; calling `detect()` yourself skips exactly the link that was missing. A cheap static companion is the grep the notes mention: a public service method called from `tests/` and never from `src/`.

**Interview answer.** "My detector tests proved the detectors were accurate and my validation tests proved the gate blocked a leaking plan, but both started from findings I'd created by hand, so neither asked who produces findings in production. The test that closes that gap drives the public upload endpoint and checks that the queue really gets a detection job and the findings table really gets the result. A test that calls the inner method as setup can't see a missing trigger."

**Common mistakes.** Treating three weeks of green as evidence the feature worked. Fixing it with a stronger assertion inside the same test — the problem is the precondition, not the assertion. Believing an accuracy benchmark says anything about whether the thing is called. The audit pivot repeats the risk: `run_audit` does not exist yet, so `tests/acceptance/test_audit_golden.py` (red on purpose) is the entrypoint-driven test written *first*.

**Related questions.** "Is there an equivalent test proving `resume_investigation` actually reaches the Skeptic and Decision nodes, rather than only that they compute the right verdict?" (Flagged as worth checking in the phase 12.5 notes.) "For the audit core, which test proves `edml audit` really runs the tracer, rather than a unit test of the tracer?" (The golden test, driven through `run_audit`.)
