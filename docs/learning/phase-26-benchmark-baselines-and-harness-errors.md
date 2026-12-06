# Phase 26 — Benchmark baselines, and why a harness error is not a measurement

Audit MVP, Week 5. Model answers for the five end-of-session questions, with Sri's answers graded inline
(he answered all five from the code; the grade was 4.5/5, the half lost on Q3's attribution).

Sources: `benchmark/systems/deepchecks_system.py`, `benchmark/score.py`, `benchmark/check.py`,
`benchmark/requirements-deepchecks.txt`, `benchmark/baseline.json`, `tests/benchmark/test_deepchecks_system.py`,
`src/app/agents/metering.py`, `src/app/application/evidence.py`, migration `c1e7a90b3d64`.

---

## The result this phase produced

|                         | edml  | Deepchecks |
| ----------------------- | ----- | ---------- |
| confirmed_recall        | 0.926 | 0.370      |
| confirmed_precision     | 1.000 | 0.313      |
| false_alarm_rate        | 0.000 | 0.875      |
| correction_error_median | 0.008 | 0.266      |
| estimate_rate           | —     | 0.000      |

Deepchecks finds what is visible in the rows (POST_OUTCOME 3/4, DUPLICATES 3/3, both together 4/4) and nothing
in the four families that are properties of the pipeline rather than the data (FIT_BEFORE_SPLIT, RESAMPLE_BEFORE_SPLIT,
ENTITY_OVERLAP, TIME_ORDER_VIOLATED: 0/4 each). That is a property of the tool — it inspects data, not the order of
steps — and the write-up should say so rather than imply a stingy mapping.

The line to say aloud: **7 of 8 clean pipelines get `DROP_COLUMN: CONFIRMED`, and it never estimates a corrected
score.** A tool that returns the same finding on sound and flawed pipelines, with no number attached, is
indistinguishable from no information.

---

## Q1. Why add an exception type that escapes `predict`'s catch-all, rather than have `_interpreter()` return a bool?

**Concept.** A harness failure and a system finding are different kinds of fact. `predict` deliberately converts a
per-case failure into `Prediction(error=...)` so one bad notebook does not abort a 33-case run — that is correct, and
it is exactly why a *harness* failure must not travel that path.

**Where it appears.** `HarnessMisconfigured` in `benchmark/systems/deepchecks_system.py`, raised by `_interpreter()`
and re-raised ahead of `except Exception` in `predict`. `run.py` calls `module.predict` bare in its loop, so the
exception stops the run on case one.

**Interview answer.** "The catch-all exists so a single unreadable notebook doesn't lose an hour of cross-validation.
But a missing interpreter says nothing about Deepchecks on any notebook, and the scorer counts an errored case as no
detection — so recording it 33 times produces a complete-looking score file in which the competitor appears to have
missed everything. I gave it its own exception type and re-raised it past the catch-all, so a misconfigured harness
fails loudly on the first case instead of quietly producing a false result about someone else's tool."

**What the bool version would have printed** (the part worth being able to recite):
- `detection_recall` 0.0, `confirmed_recall` 0.0
- `confirmed_precision` **null** — `_ratio(0, 0)` returns `None` when the denominator is 0
- `false_alarm_rate` 0.0 — flattering, because an error yields no CONFIRMED flags
- `estimate_rate` 0.0
- `correction_error_median` = median |claimed − true| over the 25 buggy cases, because `score.py`'s
  `corrections.append` falls back to `t.claimed_score` when the estimate is `None` — i.e. scored *as if* the system
  had accepted the inflated score
- `error_rate` 1.0 — **the only field in the file that distinguishes a broken harness from a total miss**

**Also true, and Sri raised it unprompted:** `run.py` skips a case when its result file exists, so 33 error files
poison the resumable cache until `--fresh`. Recovering from the real incident meant deleting 27 error files by hand
while preserving the 6 genuine ones.

**Common mistakes.**
- Treating the catch-all as the bug. It is right; the bug was having only one channel for two kinds of failure.
- Putting the check at module import. Simpler, but it breaks `tests/benchmark/test_frontier_system.py`, which imports
  `detections_from` without the variable set.
- Assuming a guard inside `_run_suite` is enough. Without its own type, it is swallowed and counted.

---

## Q2. Why must `error_rate` be a *gated* metric and not merely a reported one?

**Concept.** Errors are not neutral in a scorer that treats "errored" as "detected nothing". They are **rewarded** on
the precision side.

**Where it appears.** `check.py:RECORDED` lists all six metrics with `MARGIN = 0.05`; `score.py:LOWER_IS_BETTER`
contains `error_rate`. `score.py` increments `errors` and sets `usable = False`, so `detections` becomes `[]`.

**Interview answer.** "Gating only the outcome metrics can be satisfied by a system that fails more often. A clean
case that crashes contributes no CONFIRMED flag, so `false_alarm_rate` and `confirmed_precision` both *improve*,
while `confirmed_recall` cannot move at all because clean cases never increment `planted`. Gating `error_rate`
is what stops 'it broke' from reading as 'it got better'."

**The two worked examples.**
1. **Clean cases crash.** Clean cases hit `if not t.expected: ... continue`, so they never touch `planted`, `found`
   or `confirmed_found`. `confirmed_recall` is immovable. For a noisy system like Deepchecks
   (`false_alarm_rate` 0.875) crashing on clean cases *removes* false alarms: 4 of the 6 gated metrics move the
   good way.
2. **Already-missed buggy cases crash.** Deepchecks scores 0/4 on four families — 16 buggy cases. Break
   `_first_split` on all 16 and `confirmed_recall` stays at exactly 0.3704, because 0 detections before equals
   0 detections after. Only `error_rate` moves, 0.0 → 16/33 = 0.4848. The same holds for the cases edml already
   misses, where `confirmed_recall` would sit at 0.9259 through a 2-case outage.
3. **Resolution.** 2 crashed cases is 2/33 ≈ 0.0606, over the 0.05 margin, so the gate fires while every other
   metric is still flat.

**Common mistakes.**
- "Errors are a wash." They are a one-sided benefit under this scorer.
- Gating only recall and precision because they sound like the real metrics.
- Forgetting that recording a baseline at `error_rate 0.0` is what arms this: that is why Deepchecks went into
  `baseline.json` even though it is a comparator and not the product.

---

## Q3. Why did `.venv-deepchecks/Scripts/python.exe` fail inside `subprocess.run` after passing `ls` and `Path.exists()`?

**Concept.** Path *resolution* (file-attribute APIs) and process *launch* (`CreateProcess`) do not accept the same
set of strings.

**Where it appears.** `_run_suite` in `benchmark/systems/deepchecks_system.py` calls `subprocess.run([python, ...])`
with `shell=False`, which hands `args[0]` to Win32 `CreateProcess`.

**Measured, all four spellings:**

| value                                              | launch     |
| -------------------------------------------------- | ---------- |
| `.venv-deepchecks/Scripts/python.exe`              | WinError 2 |
| `.venv-deepchecks\Scripts\python.exe`              | rc 0       |
| `D:/source/.../python.exe` (absolute, **forward**)  | rc 0       |
| `D:\source\...\python.exe` (absolute, backslash)    | rc 0       |

**Interview answer.** "`Path.exists()` and the shell both normalise forward slashes on a relative path against the
working directory, so the file is plainly there. `CreateProcess` is the one that refuses it: for a *relative*
executable it runs a search path, and `/` is historically the switch character rather than a separator, so the
relative forward-slash form never resolves. Make the path fully qualified and it launches — `Path(...).resolve()`
does that. The existence check from `strict=True` is a separate benefit."

**The correction worth holding on to.** It is tempting to say `resolve()` fixed it *because* it produced backslashes.
It did not: absolute-with-forward-slashes launches fine. **Absoluteness is the operative property**; the separator
change is a side effect of Win32 normalising a fully-qualified path. Getting this backwards survives until an
interviewer asks "so would forward slashes work if the path were absolute?".

**Common mistakes.**
- Blaming the slash direction (the half-mark lost here).
- Blaming `strict=True`, which only adds the existence check.
- Concluding "always use absolute paths" without being able to say which call rejected the relative one.

---

## Q4. (Phase 14) A lease is reaped mid-node and the node is redelivered. How many `agent_runs` rows, is that right, and what would idempotency have broken?

**Answer: two rows, and that is correct.**

**Where it appears.** `agent_run_scope` in `src/app/agents/metering.py` builds the `AgentRun` and calls `_write` in
its `finally`, in its own transaction. Worker 1 therefore commits its row *before* `complete()` fails with
`LEASE_LOST` (the `AND locked_by = :owner` predicate matches 0 rows). Worker 2 runs the redelivered node inside its
own scope and commits a second row.

**Interview answer.** "`agent_runs` is a ledger of paid attempts, not a projection of state. The node really did run
twice and the provider really billed two requests, so two rows is the honest record. Idempotency belongs on the
*effects* — `executions.idempotency_key` — not on the accounting."

**Both ways idempotency breaks it.**
- `ON CONFLICT DO NOTHING`: the second row is silently dropped, so tokens, cost and latency are under-reported on
  exactly the stalled-and-redelivered runs you most want to see.
- A bare unique constraint with no conflict clause: `_write(raising=...)` **propagates** on the success path
  (`if raising: record(run); return`), so worker 2's `finally` raises `IntegrityError` and fails a *healthy*
  redelivered job — the queue redelivers, re-runs and re-pays until DEAD.

**The limit of the ledger (the hard-kill branch).** If worker 1 is `SIGKILL`ed rather than stalled, the `finally`
never runs: one row, and the tokens worker 1 actually spent are lost. So the guarantee is "every attempt that
survived to its `finally`", not "every attempt". Say it that way: *at-least-once delivery buys
at-most-once-per-surviving-attempt accounting, and the gap is accepted because closing it would mean a distributed
transaction with the model provider.*

**Common mistakes.**
- Saying one row, because the lease was lost. The write happens in `finally`, before `complete()` is attempted.
- Calling the duplicate a bug. Double-billing is a fact; hiding it is the bug.
- Forgetting that `finally` deliberately does not mask the step's own exception on the ERROR path.

---

## Q5. (Phase 10) Why is evidence idempotency keyed on `derivation_key` and not on the execution? Why doesn't `ON CONFLICT` save you?

**Concept.** The uniqueness that matters is "this fact, derived from this thing, for this investigation" — which is
not execution-shaped, because some evidence is derived from the dataset version and outlives any one execution.

**Where it appears.** Migration `c1e7a90b3d64`: `UNIQUE (investigation_id, derivation_key)` as
`evidence_derivation_key_uq`. `EvidenceService.collect` filters on `derivation_key not in existing_evidence`, and
`_row` sets `execution_id=execution_id if scoped_to_execution else None`, so `LEAKAGE_SIGNAL:{finding.id}` and
`DATASET_PROFILE` rows carry **NULL**.

**The two failures under execution-scoped keys.**
1. **Failed execution.** Execution 1's containers die, so there are no measured folds and `collect` commits only the
   dataset-level rows — all with `execution_id = NULL`. A check asking "has this execution been collected?" finds
   nothing for execution 1, re-derives the same `LEAKAGE_SIGNAL` and `DATASET_PROFILE` keys, and hits
   `evidence_derivation_key_uq`.
2. **Revise and rerun (week 11).** Execution 2 runs under the same investigation and dataset version. "Has
   execution 2 been collected?" is false, so `_dataset_evidence` re-derives identical keys and collides with
   execution 1's rows. `IntegrityError` is uncaught, so the job retries identically to DEAD.

**Why `ON CONFLICT` is not the fix.**
- Keep `UNIQUE (investigation_id, derivation_key)` and add `DO NOTHING`: the repository uses `add_all`, and
  `evidence_by_key` hands downstream code the **in-memory** row with a fresh `new_id()` that was never inserted.
  Postgres kept execution 1's id. Every `ClaimEvidence` edge built from that map points at an evidence id that does
  not exist — a dangling FK, not a miscount. `collect` also loses its clean
  `if not rows and not claims: return EvidenceCollection(was_replayed=True)` short-circuit, and `DO NOTHING` would
  mask a genuine key collision between two different derivations.
- Scope the constraint to the execution instead: the conflict never fires, execution 2 writes a duplicate
  `LEAKAGE_SIGNAL` row for the same finding, and the Skeptic counts one leakage fact twice.

**Common mistakes.**
- Assuming all evidence is execution-scoped. The NULL `execution_id` rows are the whole problem.
- Reaching for `ON CONFLICT` before asking what the returned id is used for.
- Thinking the constraint is belt-and-braces. It is the thing that turned a silent double-count into a loud failure.

---

## Related questions

- Which of the six gated metrics can be improved by making a system crash more often? (Four.)
- `estimate_rate` is reported but what does a 0.0 mean for a user, as opposed to a low recall?
- Why does Deepchecks score 0/4 on FIT_BEFORE_SPLIT, and why is that not a mapping bug?
- If `agent_runs` under-reports on hard kill, what would it take to close the gap, and why don't we?
