# Phase 10 — Evidence, claims, provenance and the claim graph

Revision notes from the week-10 build session (2026-09-18), graded live against five
unseen questions. Format per `CLAUDE.md` §11: Concept → Where it appears → Interview
answer → Common mistakes → Related questions.

**Scorecard: 3 correct, 1 correct with an important gap, 1 correct but soft on the
counter-argument.** The gap was not a small one — the answer to Q2 described what the
code *did* accurately enough to expose that what it did was wrong, and the pairing guard
in `domain/evidence.py::_same_split` exists because of it.

---

## 1. NULLs are distinct in a unique index

**Concept.** A `UNIQUE` constraint does not constrain rows whose key contains a NULL.
Postgres — and the SQL standard — treat each NULL as distinct from every other NULL, so
any number of rows with a NULL in the key can coexist under the same unique constraint.

**Where it appears.** Migration `c1e7a90b3d64`. `evidence.derivation_key` is `NOT NULL`
under `UNIQUE (investigation_id, derivation_key)`; `claims.derivation_key` is **nullable**
under the identically-shaped `claims_derivation_key_uq`. Every evidence row is machine-
derived, so it always has a key. A claim may be typed by a human (`created_by = 'user'`)
and have no derivation at all.

**Interview answer.** "The unique constraint binds every derived claim and ignores every
hand-written one, and that falls out of standard SQL semantics rather than needing a
partial index: NULLs are distinct in a unique index, so rows with a NULL key are exempt
from the check entirely. Since Postgres 15 you can opt out with `UNIQUE NULLS NOT
DISTINCT` if you want the opposite — the default is the behaviour I wanted here."

**Sri's answer: correct.** Reviewer wrong, NULLS DISTINCT, and the asymmetry explained
correctly — machine-derived rows always have a key, human-authored claims do not.

**What to add.** Two things:

1. The exemption is on the **whole key**, not the nullable column. If *any* column of a
   multi-column unique key is NULL, that row is not compared against anything. Worth
   saying explicitly, because it is what makes the composite key behave the way the
   design wants.
2. **The residual risk this creates, which is the follow-up an interviewer would ask.**
   The nullable key gives no protection against a *bug*. If a future code path derives a
   claim and forgets to set `derivation_key`, every redelivery writes another copy, and
   the constraint says nothing — it cannot tell "a human wrote this" from "we forgot the
   key." The `NOT NULL` on `evidence` is what makes that class of bug impossible on the
   table where it matters most; on `claims` it is a knowingly accepted gap.

**Common mistakes.**
- Inventing a sentinel (empty string, a zero UUID) to make the column `NOT NULL`. That
  makes two hand-written claims collide — the exact bug the reviewer imagined, created by
  trying to prevent it.
- Assuming `UNIQUE` implies `NOT NULL`. It does not, in any mainstream SQL database.

**Related questions.** If you wanted *at most one* hand-written claim per investigation,
what would you change? (`UNIQUE NULLS NOT DISTINCT`, PG15+, or a partial unique index on
`(investigation_id) WHERE derivation_key IS NULL`.)

---

## 2. Paired comparison — and why `fold_index` equality is not enough

**Concept.** Comparing two models by subtracting their mean scores throws away the fact
that both faced the *same* folds. Differencing per fold cancels the fold-to-fold
difficulty that both models shared and leaves the difference between the models, which
is a much tighter estimate. But pairing is only valid when fold *i* really is the same
rows for both.

**Where it appears.** `src/app/domain/evidence.py::comparison_evidence`,
`_paired_deltas`, and — added during this session — `_same_split`.

**Interview answer.** "Both experiments run the same splitter with the same seed, so fold
3 of the candidate and fold 3 of the baseline are literally the same test rows.
Differencing per fold removes the shared difficulty and leaves the model difference,
which gives a much smaller standard deviation than subtracting two means — and that
spread is what the Skeptic weighs a 1.5% delta against. The guard is that I compare the
stored `validation_spec` first: equal `fold_index` only means equal rows if the strategy,
`n_splits`, shuffle and seed all match. Otherwise I report the difference of means and
label it, because a comparison that claims to be paired and isn't is worse than no
comparison at all."

**Sri's answer: the mechanism and the motivation were right; the scenario exposed a
defect.**

Right: `paired: true`, `folds_compared: 3` over the overlapping indexes 0–2 — that *was*
exactly what the code did. Right on why pairing beats difference-of-means: variance
cancellation, tighter uncertainty, and the link to week 11's significance judgement.

Wrong in one detail: `delta` is **not** computed over the overlapping folds. It is
`candidate_summary.mean - baseline_summary.mean`, each averaged over every fold that
experiment measured — 5 and 3 respectively in that scenario. Only `signed_delta` and
`signed_delta_stdev` come from the paired subset. The two can legitimately disagree, and
the payload now documents that they can.

**The defect the answer surfaced.** In that scenario the pairing was *wrong to exist*.
Fold 0 of a 3-way stratified split and fold 0 of a 5-way split share an integer and
nothing else — different rows, different sizes, no pairing relationship. The original
`_paired_deltas` keyed on `fold_index` alone and would happily difference them, producing
a number carrying `paired: true`. That is the worst kind of wrong: it claims a precision
it does not have, and nothing raises.

The fix is `_same_split`, which compares the two stored `validation_spec` documents
before any pairing is attempted, and a `pairing` field in the payload that says which of
three things happened — `by_fold_index`, `validation_differs`, or `no_common_folds`. It
fails closed: an empty or unknown spec on either side is treated as not matching, because
an unknown split is not a matching split.

Tests: `test_the_same_fold_index_on_a_different_split_is_not_a_pair`,
`test_a_different_seed_is_a_different_split` (same strategy, same `n_splits`, different
seed — nothing about the shapes looks wrong, which is what makes it the subtler half),
`test_an_unknown_split_is_not_treated_as_a_matching_one`, and
`test_a_lost_fold_still_pairs_on_what_survived`.

**Common mistakes.**
- Zipping two fold lists positionally. Same length is not same folds, and the result
  looks exactly like a correct paired comparison.
- Treating matching fold *counts* as proof of matching splits. A different seed produces
  the same count and different rows.
- Reporting a single number and dropping the spread. The delta without its variance is
  the "0.94 sounds good" failure this whole product exists to prevent.

**Related questions.** Why is a paired t-test not computed here? (Week 11's job. Week 10
records direction and spread; deciding whether a difference is *meaningful* is the
Skeptic's, and separating the two stops `+0.0001` becoming a supported claim by
arithmetic accident.)

---

## 3. Idempotency across redelivery — the check and the constraint

**Concept.** At-least-once delivery means any side effect can be replayed. Protection has
two halves: an application-level check, which makes the replay a clean no-op, and a
database constraint, which makes it *impossible* when two deliveries race.

**Where it appears.** `application/evidence.py::collect` (the key comparison) and
`evidence_derivation_key_uq` / `claims_derivation_key_uq` in migration `c1e7a90b3d64`.
The same pairing as `ExecutionService.execute` + `experiments_execution_plan_uq` (week 9)
and the queue's idempotency index (week 8).

**Interview answer.** "Collection is keyed on what each row is derived from —
`MODEL_COMPARISON:<candidate>:<baseline>`, `LEAKAGE_SIGNAL:<finding>` — so a replay
derives the same keys, finds them present and writes nothing. The check is for a clean
no-op; the unique constraint is for correctness, because two concurrent deliveries can
both pass a check before either commits. A check alone is a TOCTOU race, and a constraint
alone turns a normal redelivery into a failed job."

**Sri's answer: correct**, including the walkthrough and both constraint names.

**What to add.** Three refinements:

1. **There is no "uncommitted checkpoint."** LangGraph writes a checkpoint per super-step,
   so what survives is the checkpoint written *after* `execute_plan`. The replay resumes
   from that committed checkpoint and re-runs `collect_evidence`. Loose phrasing, but the
   precise version is what an interviewer is listening for.
2. **`execute_plan` replays too**, and returns `was_replayed=True` off
   `experiments_execution_plan_uq` — so the models are not retrained either. The
   idempotency is layered, not a single check.
3. **What "the constraint stops it" actually costs.** Without the application check, the
   duplicate insert raises `IntegrityError`, which nothing catches — so the job fails, is
   retried, and fails identically every time until it is marked DEAD. The constraint
   guarantees correctness, not availability. That is precisely why both exist.

**Common mistakes.**
- Choosing between the check and the constraint. They solve different problems.
- Keying idempotency on the *job* or the *execution* rather than on the derivation. See
  §4 below — that was a real bug in this week's first draft.

**Related questions.** Why is the whole collection one transaction? (A claim pointing at
evidence that was never written is an unfalsifiable citation — and the skip-if-present
logic relies on it: because a claim and its edge commit together, a claim whose key is
present is a claim whose edge is present.)

---

## 4. Scope an idempotency key to what the row is *about*

**Concept.** An idempotency key has a natural scope, and choosing the wrong one produces
bugs that only appear in the failure paths nobody exercises.

**Where it appears.** `application/evidence.py::collect`. The first draft asked "has this
execution been collected?" — and it was wrong twice over:

- An execution whose containers all died writes no execution-scoped evidence. The check
  finds nothing, re-derives the dataset-level rows, and hits the unique violation.
- Week 11's revise-and-rerun gives one investigation a *second* execution, which
  re-derives the same `LEAKAGE_SIGNAL` keys from the same findings and fails the same
  way.

**Interview answer.** "The key names what the row was derived from, not which job derived
it. A leakage signal is true of the dataset version, so it is written once per
investigation; a model comparison is true of two specific experiments, so a second
execution writes new ones. Scoping the check to the execution looked equivalent and broke
in both directions — on a failed execution and on a rerun."

**Common mistakes.** Assuming the unit of work and the unit of idempotency are the same
thing. They coincide on the happy path and diverge exactly where it matters.

---

## 5. (Week 8, spaced repetition) The ownership guard on a terminal write

**Concept.** A worker can lose its lease without knowing — a stop-the-world GC, a
hypervisor migration, a suspended laptop. When it wakes, it must not be able to stamp a
terminal status over a job another process is actively running.

**Where it appears.** `SqlAlchemyJobRepository.complete()`, whose `UPDATE` carries
`AND (CAST(:owner AS TEXT) IS NULL OR locked_by = CAST(:owner AS TEXT))` and
`AND status IN ('RUNNING','CANCEL_REQUESTED')`. It returns `False` when it matched no
rows; the worker surfaces that as the `LEASE_LOST` outcome (`worker/loop.py`, logged at
warning). The heartbeat thread also sets a `lease_lost` event
(`worker/heartbeat.py:129`), so a long-running handler can find out before it finishes.

**Interview answer.** "The completing `UPDATE` is a compare-and-set: it only matches if
`locked_by` is still this worker. After the reaper requeued the job and a second worker
claimed it, the first worker's update matches zero rows, returns False, and the job stays
RUNNING under the second worker. The side effects the first worker already committed are
made harmless by the consumer's own idempotency keys, not by this check — that is the
division of labour: at-least-once delivery plus idempotent consumers."

**Sri's answer: correct**, including that the row is untouched and that the side effects
are absorbed by consumer idempotency.

**One vocabulary correction worth making.** He labelled this "fencing tokens." It is an
**ownership guard** — a compare-and-set on `locked_by`. A true fencing token (Kleppmann's
term) is a **monotonically increasing number** issued with the lease and checked by the
*downstream resource*, so a stale writer is rejected by storage itself even if it never
touches the job row. The guard here protects the job row only; it cannot stop a zombie
worker writing to S3 or Postgres directly. That is not a gap — it is why the consumers
are idempotent — but the two mechanisms are different, and interviewers who know the term
will push on it.

**Related questions.** Why does the guard also check `status IN ('RUNNING',
'CANCEL_REQUESTED')`? (A job already reaped to QUEUED must not be completed by anyone.)

---

## 6. (Week 5, spaced repetition) Precision, recall, and which error you buy

**Concept.** A leakage detector is a classifier. Its errors have asymmetric costs, and
which one you optimise for is a product decision, not a modelling one.

**Where it appears.** `src/app/ml/evaluation.py` (its module docstring argues the
trade-off explicitly), the 12-dataset labelled suite that is **half clean on purpose**,
and the CI gate set at measured-minus-margin. Measured: recall 1.000 on every detector,
overall precision 0.857.

**Interview answer.** "A false negative is leakage that ships — a model deployed on a
feature that won't exist at inference time, which is the one failure this product exists
to prevent. So the detectors are tuned for recall and the residual false positives are
managed through severity tiers: only a `critical` finding is a hard gate on a plan, a
`warning` is advisory. I can quote the numbers because half the evaluation suite is clean
datasets specifically so precision is measurable, and CI gates on what was measured minus
a margin rather than on a target I'd like to hit."

**Sri's answer: correct on the asymmetry and the threshold trap.**

**Where it was soft — and this is the interviewer's actual follow-up.** He described false
positives as "a low-cost, advisory warning." Per incident, yes. **They compound**, and
`ml/evaluation.py` says so directly: a tool that flags honest features trains its users to
dismiss every finding, at which point the true positives stop working too. A detector at
recall 1.000 that nobody reads has the same real-world recall as one at 0.0. The right
answer names both costs and then explains why the *product* absorbs false positives —
severity tiers, and a human approving every plan — rather than claiming they are cheap.

Also missing: the concrete design choices that make the number defensible — the suite is
deliberately half clean (otherwise precision cannot be measured at all), and the CI gate
is set at measured-minus-margin rather than at an aspirational target.

**Common mistakes.**
- Quoting F1. It blends exactly the trade-off that needs to stay visible — which is why
  `format_report` prints precision and recall per code.
- Claiming "we optimise for recall" without being able to say what the false positives
  cost or who absorbs them.

**Related questions.** Why is precision defined as 1.0 when a detector fires on nothing?
(It has made no incorrect claims — and its recall will be 0.0, which is why the two are
always reported together.)
