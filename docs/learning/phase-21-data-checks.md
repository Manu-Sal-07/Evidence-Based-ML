# Phase 21 — Audit Week 2: data checks (hypotheses, not verdicts)

Model answers for the end-of-session quiz. Written so they are useful cold. Where an answer rests on a
number we measured, the number is named; where it is unmeasured, that is said.

Code: `src/app/audit/analysis/data_checks.py`, `tests/unit/test_data_checks.py`,
`tests/unit/test_reconstruction.py` (the fixture-level exit test), `PROGRESS.md` ("step 4").

---

## Q1. Why do data checks only *propose* hypotheses and leave the verdict to Week-3 interventions?

**Concept.** Two different questions: "is there something suspicious?" (cheap, statistical, easy to get
wrong) and "does it change the score?" (expensive, measured, and the only thing a user cares about). A
check answers the first. An intervention answers the second by re-running the user's pipeline with the
problem fixed and measuring the difference.

**Where it appears.** The module docstring of `data_checks.py`: "It proposes candidates; it never
concludes." Each `DataFinding` carries an `intervention` from the allow-list (`DROP_COLUMN`,
`GROUP_SPLIT`, `TIME_SPLIT`, `DEDUPLICATE_THEN_SPLIT`) and a `measure` that says why it was raised. The
verdict policy (Week 3) needs a confidence interval excluding zero and a drop of at least 0.01 before
anything is CONFIRMED.

**Interview answer.** "A heuristic can tell you a column looks suspicious, but only a rerun can tell you
it inflated the score. So the checks are deliberately generous candidate generators and the verdict is
computed from a measured score change with a confidence interval. A false hypothesis costs one extra
intervention run; a false verdict tells a user their honest result is inflated, or their inflated result is
fine, and that is the one failure this product exists to prevent."

**Cost comparison.**
- False hypothesis: wasted compute, and at worst a finding that stays "not confirmed" in the report.
  Bounded, visible, harmless.
- False verdict (either direction): a wrong claim about someone's work. Unbounded, and it destroys trust
  in every other verdict.

**Common mistakes.**
- Saying "so thresholds don't matter". They do: the clean notebook must produce no hypothesis (see Q2),
  because noisy hypotheses waste runs and bury real ones.
- Thinking the check "found the leak". It found a pattern consistent with one.

**Related questions.** Why does the Skeptic's verdict in the platform come from a deterministic policy over
`Finding` objects rather than from the LLM? (Same principle: the thing that proposes is not the thing that
decides.)

---

## Q2. The proxy-column check flagged the clean notebook. What did we do, what evidence justified 0.50, and what is still unmeasured?

**Concept.** A threshold is a claim about the world. Moving it to make a test pass is tuning; moving it
because independent evidence says where legitimate features sit is calibration. The difference is whether
you can name the evidence.

**Where it appears.** `PROXY_MIN_MI = 0.50` and its comment in `data_checks.py`. The first run of
the dev script, at a first-guess threshold of 0.10, reported `TARGET_PROXY_COLUMN` on `clean` (`f1`, NMI
0.408), `fit_before_split` (0.133) and `smote_before_split` (`f0`, 0.246) — an ordinary strongest feature in
`make_classification` data, not a leak. Even the advisory 0.30 floor would still flag `clean`. `ml/leakage.py` had already measured
that "the strongest *legitimate* feature in the suite reaches 0.50" across its 12-dataset labelled suite,
and a 3%-noisy re-encoding of the target at 0.78. At 0.50 the planted `retention_offer_minutes` (NMI 0.694)
still fires; every non-planted fixture is quiet.

**Interview answer.** "With a first-guess threshold of 0.10 the check flagged the strongest legitimate feature in
three fixtures, including the clean one, and 0.30 would still have flagged the clean one. I didn't pick 0.50 to fit those fixtures: an earlier, separately
built labelled suite had already measured the strongest legitimate feature at 0.50, so that's the floor
below which 'very predictive' just means 'a good feature'. The remaining gates, a multiple of the noise
floor and a multiple of the median of the other features, stay on. What I can't claim is precision on real
notebooks — that's unmeasured until the week-5 benchmark."

**What is still unmeasured.**
- Precision and recall of this check on real, messy notebooks. We have six constructed fixtures and a
  12-dataset suite from a different task (tabular uploads, not user pipelines).
- Whether 0.50 is too high: a real post-outcome column that is only moderately informative (NMI 0.3–0.5)
  is missed by design. This is a recall cost accepted to keep the clean notebook clean, and it should be
  stated in the report, not hidden.
- The fixture that proves it fires has one very strong planted column. A subtler proxy would test it
  harder.

**Common mistakes.**
- Claiming "0.50 is the right threshold". The honest claim is "0.50 is the best-supported floor we have,
  and it is untested outside the fixtures".
- Forgetting that this is a calibration done on the very fixtures that serve as the exit test. The
  independent evidence (the old suite) is what keeps that from being circular.

**Related questions.** Phase 5: why did CI gate at "measured minus a margin" rather than at an aspirational
precision target? (Same discipline: thresholds come from measurement.)

---

## Q3. The capture holds only X and y. How can the audit detect entity overlap when `customer_id` was dropped before fitting, and what can it not detect?

**Concept.** The capture records what the estimator and splitter *saw*. Anything the user removed before
`fit` or `cross_val_score` is invisible. The audit therefore detects the *shadow* of an entity column in the
features, and says so, rather than claiming to see the column.

**Where it appears.** `_entity_groups()` in `data_checks.py`. In the `entity_overlap` fixture,
`customer_id` is excluded from `features`, but `attr0..attr3` are per-customer attributes copied onto each
of the customer's 12 rows. A float column with non-integer values should almost never repeat exactly by
chance, so a column with `nunique / n_rows <= 0.5` is an entity-level attribute. Rows are grouped by the
tuple of all such columns (150 groups over 1800 rows), and the check measures the share of validation rows
whose group also appears in training under the user's own recomputed folds (100% under shuffled `KFold`).
The unit test `test_entity_overlap_is_found_under_shuffled_kfold_and_not_under_grouped_folds` shows the
negative: `GroupKFold` gives 0% overlap and no finding.

**Interview answer.** "I can't see the dropped ID, but I can see its fingerprints: continuous features that
repeat exactly are copies of entity-level attributes, and grouping rows by those recovers the entities.
Then I recompute the user's own folds and measure how many validation rows share a group with training
rows. It's inference, so it's labelled `inferred: true`, and a user-confirmed column can override it. It
can't see entities whose attributes don't survive into the features."

**What it cannot detect.**
- An entity whose repeating attributes were all dropped or are not floats (integer or categorical
  attributes are excluded on purpose, since low-cardinality categoricals like "plan type" repeat naturally).
- Entities with only one row each, or groups smaller than 90% coverage (`ENTITY_MIN_GROUPED_ROWS`).
- A time column that was dropped before fitting (the time check needs a monotone numeric column or a
  datetime in X). `day_number` in the `time_leak` fixture works only because it *was* a feature.
- Leakage through the dropped column's *other* effects, for example a target-encoded ID.

**Common mistakes.**
- Claiming the audit "detects entity leakage". It detects entity-overlap *inferred from feature
  repetition*, which is narrower.
- Assuming integer ID columns are caught by inference. They are not; they need the user-confirmed hint
  (`entity_columns`), which the CLI will collect in Week 4.

**Related questions.** Why is `train_test_split(np.arange(n), ...)` with the captured parameters enough to
recover the user's holdout split indices (`plan_folds`)? (Same seed and parameters give the same
permutation.)

---

## Q4 (earlier). ADR-015 Rule 1 — why must the parent never unpickle a capture, and how is that enforced mechanically?

**Concept.** `pickle.loads` runs arbitrary code chosen by whoever produced the bytes. The capture is
produced by the user's pipeline, which for `--docker` is code the user does not trust. Unpickling it in the
parent hands that code the parent's privileges, defeating the sandbox that contained it.

**Where it appears.** ADR-015 (Rule 1); `reconstruct/replay.py`, the only module that unpickles, which
runs only in the analysis worker (a subprocess locally, a container with `--docker`); the parent reads
only `capture_index.json` and the worker's JSON. Enforcement is mechanical, in two places:
- `pyproject.toml` import-linter contract "parent-side audit modules never import pickle" (forbids
  `pickle`, `cPickle`, `dill`, `cloudpickle`, `joblib` from `inspect`, `trace.runner`,
  `trace.docker_runner`, `trace.model`, `analysis.runner`, `analysis.models`, `reconstruct.plan`). It was
  shown to fire by injecting `import pickle` into `plan.py` and watching CI-style `lint-imports` break.
- `tests/security/test_audit_no_parent_unpickle.py`, a tripwire test.

**Interview answer.** "Unpickling is code execution, and the capture comes from the code we're auditing, so
unpickling in the parent would give it the parent's rights. The parent only ever reads JSON; objects are
opened in a worker inside the sandbox. And it isn't a convention: an import-linter contract fails the
build if a parent-side module imports pickle, and I checked it by injecting an import and seeing it break.
A dependency rule that isn't tested is a comment."

**Common mistakes.**
- Believing a contract proves safety. It stops *accidental* imports in listed modules; a module missing
  from `source_modules` is unprotected, so new parent-side modules must be added to the list.
- Thinking local mode is isolated. It is a plain subprocess, acceptable only for your own code
  (ADR-015); untrusted code needs `--docker`.
- Forgetting the worker's *output* is also hostile: it is size-capped and parsed against a strict schema
  (`read_result`).

**Related questions.** Why is the worker's JSON result parsed with `extra="forbid", strict=True`? What
happens if the worker crashes? (It becomes `unverifiable` with a reason, never an exception that aborts the
audit.)

---

## Q5 (earlier). Phase 8 — why does the job queue retry infrastructure failures only, not domain failures?

**Concept.** A retry is only useful if the second attempt can plausibly differ from the first. An
infrastructure failure (a dropped connection, a reaped lease, a container that could not start) is
transient, so waiting helps. A domain failure (the plan failed validation, the dataset is unusable) is
deterministic given the same input, so retrying reaches the same conclusion — and re-bills any LLM calls
made along the way.

**Where it appears.** `docs/learning/phase-08*.md` §3, "retry infrastructure, never retry input", and the
job handlers: a handler that has *recorded* a domain failure returns normally so the queue sees success;
only an exception (infrastructure) triggers retry with backoff and full jitter.

**Interview answer.** "The queue retries what could succeed on a second try. A flaky network or a crashed
worker can; a plan that fails validation can't, because it will fail the same way and cost the same LLM
tokens again. So domain failures are recorded as results and the handler returns normally. Only
unexpected exceptions are retried, with exponential backoff and jitter so retries don't synchronise."

**Common mistakes.**
- Retrying everything "to be safe". That multiplies cost and delays reporting a real failure.
- Letting a handler raise for a domain error. The queue then retries it as if infrastructure had failed.

**Connection to this phase.** The analysis runner follows the same philosophy: a replay that raises or
diverges is a *result* (`unverifiable` / `diverged`), not an exception. The audit must be able to say
"I could not verify this" without being retried into a different answer.

**Related questions.** Phase 14: why is the `agent_runs` ledger deliberately not idempotent when job
handlers are? (A ledger records every paid attempt; idempotency belongs where repeating the effect is
harmful.)
