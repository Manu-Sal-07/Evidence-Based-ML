# Phase 19 — Audit pivot, Week 2: the capture artifact, the unpickle tripwire, lineage by fingerprint, and two reviews

> **MODEL ANSWERS written by a sub-agent at Sri's request; Sri has not yet attempted these. Read, then self-test by covering the answer.**

Companion to the Week 2 quiz (2026-12-04). Format per `CLAUDE.md` §11: Concept → Where it appears → Interview answer → Common mistakes → Related questions. Questions 1–3 are about Week 2 work; 4–5 are spaced repetition from phases 13 and 3.

---

## 1. Why the capture is per-item pickles inside one file, and why it stores unfitted clones

**Concept.** The capture has to carry Python objects out of a process the audit does not trust, so pickle is unavoidable. Two design choices limit the damage. First, structure the file so one bad object cannot sink the rest. Second, store the *least* object that does the job: an unfitted clone, not the fitted estimator.

**Where it appears.** `src/app/audit/trace/capture.py`.
- The module docstring (lines 7–9) states the layout: `capture.pkl` is a `dict[str, bytes]`, each value *one separately pickled item*.
- `_store` (line 185) pickles each item on its own. On failure it writes an index entry `"not picklable: <ExceptionType>"` and moves on, instead of raising. Only successes go into `blobs`.
- `finalize` (line 140) pickles the outer dict of bytes last.
- Estimator capture calls `sklearn.base.clone(estimator)` (line 72). If clone itself fails, a `_Failure` (line 74) becomes an index entry with an error, not a crash. `record_cv` (lines 96–99) does the same for the CV helper's estimator and splitter.
- The unfitted-clone rationale is in the docstring at lines 18–20. A test pins the behaviour: `tests/unit/test_trace_capture.py` asserts `fitted: False` on the loaded clone, and that a `FunctionTransformer(lambda ...)` costs only that one item.

**Interview answer (say this out loud).** "I pickle each captured object separately and put the byte strings in one outer dict. A single unpicklable object, say a lambda inside a `FunctionTransformer`, then costs me that one step, which gets reported as uncaptured and therefore unverifiable, instead of destroying the whole capture. I store `sklearn.clone` of each estimator, never the fitted object. A clone is rebuilt from constructor parameters alone, so it is small and it carries none of the state learned from all rows, which is exactly the contamination an intervention exists to remove. It also means my interventions refit from scratch inside each fold by construction."

**Common mistakes.**
- Pickling the whole object graph in one call. One lambda or open file handle then fails the entire dump, and you cannot tell which part was at fault.
- Storing the fitted estimator "because it has more information". A fitted object carries the leaked statistics (the scaler's means over all rows, the selector's chosen columns), so reusing it would silently reintroduce the leak in a re-run.
- Thinking the outer pickle is safe because it only contains bytes. It is still a pickle, so it is still loaded only inside a sandbox (see question 2).

**Related questions.**
- "What does the audit do when `clone` itself raises?" The `_Failure` path records the reason in the index and the step is UNVERIFIABLE, never guessed.
- "Why dedupe data by content fingerprint (`_keep_data`) rather than by `id()`?" The same frame passed to ten calls is stored once, and `.copy()` or `.values` do not break the match.
- "What stops a notebook that builds a new frame every loop iteration from making the capture a copy of its heap?" `MAX_DATASETS`, `MAX_CELLS` and `MAX_ROWS` (lines 31–37), with subsampling flagged in the index.

---

## 2. What the no-parent-unpickle tripwire proves, and why the tripwire has its own test

**Concept.** A pickle written by hostile code executes that code when loaded (ADR-015, Rule 1), so the CLI/worker parent must never load one. A rule like that is only worth something if a test fails the moment someone breaks it. A tripwire is a test double that raises if a forbidden function is called, and **a tripwire that cannot fire proves nothing**, because "the test passed" is then indistinguishable from "the test is broken".

**Where it appears.** `tests/security/test_audit_no_parent_unpickle.py`.
- The `tripwire` fixture (line 37) uses `monkeypatch.setattr` (line 48) to replace `pickle.load`, `pickle.loads` and `pickle.Unpickler` with functions that record the call and raise `AssertionError`.
- `test_running_a_script_never_unpickles_in_the_parent` (line 52) and `test_running_a_notebook_never_unpickles_in_the_parent` (line 68) run the real `LocalTraceRunner` through the parent, then assert `tripwire == []` (lines 63 and 82). The script test first asserts that `capture.pkl` exists, so there is a real artifact the parent could have opened and did not.
- `test_the_tripwire_itself_works` (line 87) calls `pickle.loads(b"")` on purpose, expects the `AssertionError`, and checks `tripwire == ["loads"]`. Its docstring (line 88) is the whole argument: "A tripwire that cannot fire proves nothing."

**Why the kernel subprocess is unaffected.** `monkeypatch.setattr` changes attributes of the `pickle` module *object inside the pytest process*. The notebook kernel and the script runner are separate OS processes that import their own fresh copy of `pickle`, so the patch never reaches them. That is the point, as the module docstring says: only the sandbox (and the user's own process, which writes the pickle) may touch pickles. If the patch did leak into the child, the capture would fail to be written and the test would be asserting on a broken run.

**Interview answer (say this out loud).** "The security property is that the parent process never deserialises anything the user's code produced, because that would be remote code execution. I test it with a tripwire: I replace `pickle.load`, `loads` and `Unpickler` with functions that raise, run the real runner through the parent, and assert none were called. I also assert the artifact exists, so the test is about a real file that could have been opened. And I wrote a separate test that deliberately trips the wire, because a guard that can never fire would pass forever and prove nothing. The child processes are unaffected because monkeypatching only changes the pytest process's copy of the module."

**Common mistakes.**
- Asserting only "no exception was raised", without checking an artifact was present. A runner that produced nothing would also "never unpickle".
- Patching only `pickle.load`. `loads` and `Unpickler` are equally dangerous entry points.
- Believing the tripwire covers the whole system. It covers the parent's Python calls; `pandas.read_pickle` or `joblib.load` are other doors, and this test would not see them unless they route through `pickle`.
- Inspecting capture contents in the test process "just to check". Contents are inspected by a child process in `tests/unit/test_trace_capture.py`, because the rule applies to tests too.

**Related questions.**
- "What does the parent read instead?" `capture_index.json`, validated by `load_capture_index` against an allow-list of kinds and a size cap (hostile-index test in `test_trace_capture.py`).
- "How would you also catch `joblib.load` or `pandas.read_pickle`?" Add them to the tripwire list, or add an import-linter-style contract that the audit parent modules do not import them.

---

## 3. Lineage by fingerprint versus `id()`, and why a weak match is reported as weak

**Concept.** To say "this scaler was fitted before the split *and its output fed the split*", the audit must follow data through the notebook. Python's `id()` is the wrong tool: `.copy()`, `.values`, `pd.concat` and slicing all create new objects, so the identity chain breaks even though the story did not change. Instead the hooks record a short **content fingerprint** (shape plus a hash of at most 64 evenly spaced rows) on each call's input (`x`) and output (`x_out`), and the check walks `x_out → x` edges backwards from the data the split consumed.

**Where it appears.** `src/app/audit/inspect/structural.py`.
- `_ancestors` (line 58) builds `produced_by`, a map from output fingerprint to the events that produced it (line 62, filled at line 66), then walks parents with a frontier (line 70), returning every fingerprint the split input was derived from.
- `_fits_before_split` (line 81) keeps only top-level `fit`/`fit_transform` events before the split, fitted on exactly `total_rows` rows. It then splits them into `traced` (the step's `x_out` fingerprint is in the ancestor set) and falls back otherwise: line 102, `chosen, lineage = (traced, "fingerprint") if traced else (steps, "row-count")`. The resampling check does the same at lines 153–154.
- The `lineage` field is defined on `Hypothesis` at `src/app/audit/inspect/hypothesis.py:52`: `"fingerprint"` or `"row-count"`.
- Tests: `test_fit_before_split_is_found_with_both_steps_traced_into_the_split` expects `StandardScaler` then `SelectKBest` with `lineage == "fingerprint"`, which only works because the scaler's output fed the selector and the selector's output fed the split. `test_a_scaler_fitted_on_unrelated_data_is_not_blamed` gives the weak case.

**The `row-count` scenario.** A notebook fits `StandardScaler().fit_transform(other)` on 200 rows of *different* data, then splits a separate 200-row `X`. Same row count, no fingerprint link to the split input. The check cannot prove the scaler's output reached the split, but it also cannot rule it out: the user may have done `X = pd.DataFrame(scaled.values)` through a path that changed the sampled rows, or reassembled columns. So it reports the hypothesis with `lineage="row-count"`.

**Why report weak, rather than drop or trust.**
- *Drop it* and you get false negatives whenever fingerprinting is defeated by an innocent transform, so a real leak goes unreported.
- *Trust it* (report as `fingerprint`-grade) and you accuse an innocent scaler, which is the false alarm that makes a tool useless on its clean notebook.
- *Report it labelled weak* keeps the information, tells the report reader how much to believe it, and still routes it through an intervention: nothing is CONFIRMED until a measured rerun shows a drop (ADR-014: every structural finding must be confirmed by an intervention before it is reported as fact).

**Interview answer (say this out loud).** "I don't track data by `id()`, because copying or slicing a DataFrame changes the id without changing the data. The hooks fingerprint each call's input and output by shape plus a hash of a fixed sample of rows, and the check walks backwards from the data the split consumed to find which earlier steps produced it. If that walk reaches a pre-split transformer, the hypothesis is marked `fingerprint`. If only the row counts match, I still raise it but mark it `row-count`, meaning weak. Dropping it would hide real leaks, trusting it would accuse innocent code, and since no hypothesis becomes a finding without a measured rerun, labelling it weak is both honest and safe."

**Common mistakes.**
- Using `id()` and concluding "no lineage, so no leak" the moment a `.values` appears.
- Making the fingerprint hash the whole frame. It must stay bounded (64 rows) or tracing a large fit becomes the slow step.
- Treating a fingerprint collision as impossible. Two different frames that agree on shape and sampled rows would match. That is why the match only ever *proposes* a hypothesis.
- Forgetting the row-count guard: a transformer fitted on a subset (for example train only) is *not* "all rows" and must not be flagged.

**Related questions.**
- "Where does the weak label show up downstream?" On `Hypothesis.lineage`, and so in the report beside the finding, until the intervention measures a drop.
- "What happens for a pipeline passed to `cross_val_score`?" Its internal fits are at depth 1, and the `clean` fixture yields no hypotheses (`test_no_structural_hypothesis_where_the_code_is_structurally_fine`).

---

## 4. (Spaced repetition, phase 13) `apply_human_revision` checked `PROPOSED` only before the slow call

**Concept.** A check-then-act sequence is only safe if nothing can change the checked fact between the check and the act. A slow call in the middle (an LLM round trip) widens that gap enough for another worker to run the whole job in it. The remedy is to re-check immediately before the write.

**Where it appears.** `src/app/application/plans.py`, `PlanService.apply_human_revision` (line 760).
- First check: line 789, `if version.status != "PROPOSED":` before the slow `generate_revision` call. Per its docstring (line 771) it returns `None` when the version is no longer `PROPOSED`.
- Second check, added after the quiz found the gap: lines 838–851. The comment (lines 838–847) explains the race, and line 850–851 do the work: `current = self._plans.get_version(plan_version_id)` and `if current is None or current.status != "PROPOSED": return None`, immediately before `supersede_version` and the insert.
- Notes for the original discussion are in `docs/learning/phase-13-engineer-override.md`.

**The race, as a timeline.**
1. Worker A claims the revise job, reads version v1 as `PROPOSED` (first check passes), and starts the LLM call.
2. The call is slow. A's lease expires and the reaper makes the job visible again.
3. Worker B claims the same job, reads v1 as `PROPOSED`, runs its own LLM call, finishes, supersedes v1 and inserts v2 as `PROPOSED`.
4. Worker A finally returns from its LLM call. Without the second check it computes `next_version_number()` (which now returns 3, so the unique `(plan_id, version)` constraint does not trip) and inserts a v3 `PROPOSED`.
5. Result: two live `PROPOSED` proposals in one lineage. Neither the version-uniqueness constraint nor the revision-count constraint fires, because neither's condition is violated.

**The fix.** Re-read the version just before writing and bail out with `None` if it is no longer `PROPOSED`. The comment is explicit that the first check "only proves the version was PROPOSED before the slow call".

**Interview answer (say this out loud).** "It was a time-of-check-to-time-of-use race around a slow LLM call. I checked the plan was still `PROPOSED` at the top, but the LLM call can outlast the lease, so another worker could be redelivered the job and finish it. When the first worker came back, its stale check still said `PROPOSED`, and it inserted a second proposal with a fresh version number that dodged the uniqueness constraint. I fixed it by re-reading the status immediately before the write and returning if it had changed. A stronger variant would take a row lock or use a conditional update so the check and the write are one atomic step."

**Common mistakes.**
- Thinking the unique constraint protects you. It protects against duplicate version *numbers*, and `next_version_number()` was computed fresh.
- Thinking a shorter LLM timeout removes the race. It narrows it; the check-then-act gap is still there.
- Re-checking but not in the same transaction as the write, so a second window opens.

**Related questions.**
- "How would you make it atomic?" `SELECT ... FOR UPDATE` on the version row, or `UPDATE ... WHERE status = 'PROPOSED'` and check the row count.
- "Why is an LLM call re-billed on redelivery rather than the job being retried?" (Phase 8: the queue retries infrastructure failures only.)

---

## 5. (Spaced repetition, phase 3) Why the upload hashes and caps in a single streaming pass

**Concept.** Validating an upload by saving it first and then inspecting it makes the server a store for unbounded, unvalidated data and creates a gap in which the bytes can differ from what was checked. Hashing, counting and size-capping *while* streaming to storage removes both problems.

**Where it appears.** `src/app/infrastructure/storage/object_store.py`, `put_stream` (line 69): its docstring says it streams to storage "hashing and counting as we go" and "aborts the moment the running total exceeds" the limit. It builds `digest = hashlib.sha256()` (line 77) and wraps the stream in `_HashingLimitedReader(stream, digest, max_bytes)` (line 78), so boto3 pulls chunks through a reader that hashes, counts and checks each chunk as it passes. The caller, `src/app/application/datasets.py` (lines 131–132 and 242–243), passes `max_bytes=self._max_upload_bytes`; the first-chunk content check reads `HEAD_BYTES` before the stream is rewound (lines 109–113, 202–204). The full argument is in `docs/learning/phase-03-uploads-storage.md`, section 1.

**Interview answer (say this out loud).** "Streaming with hashing and a cap in one pass means memory stays constant regardless of file size, an oversized upload is aborted the moment it crosses the limit instead of after it has all been written, and the checksum is computed over exactly the bytes that were stored. A two-pass design, save then validate, has a time-of-check-to-time-of-use gap: anything that changes the file between the hash and the upload gives you a digest that describes different bytes than the ones in storage, which is worse than no digest because the record claims provenance it does not have. And a real HTTP body is unseekable, so a second pass would require buffering the whole thing first, which is the memory problem we were avoiding."

**Common mistakes.**
- Arguing only from I/O cost. The follow-up is "if disks were free, would two passes be fine?", and the answer has to be no (see the notes' section 1).
- Enforcing the size limit only through `Content-Length`, which a client can lie about. The cap has to be on bytes actually read.
- Hashing the stream but then re-reading the stored object for the digest, reintroducing the second pass.

**Related questions.**
- "Why is the object written to storage before the database row?" (Phase 3 notes, section 2: an orphan object is harmless; a row pointing at nothing is not.)
- "What cleans up an orphaned object from an aborted upload?" ADR-007 names a sweeper; the roadmap lists it as deferred and not yet built (storage growth, not exposure).
