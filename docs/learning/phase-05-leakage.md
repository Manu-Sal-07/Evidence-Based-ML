# Phase 5 — Leakage detection and the evaluation suite

Revision notes from the week-5 session (2026-09-12). Format per `CLAUDE.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related questions.

---

## 1. Why mutual information is implemented here rather than imported

**Concept.** A statistic that will be stored as evidence must be deterministic. An
estimator with a `random_state` cannot be one.

**Where it appears.** `src/app/ml/association.py`. `measure_association` computes
normalised mutual information from a contingency table — about 60 lines of arithmetic
— instead of calling `sklearn.feature_selection.mutual_info_classif`.

**Interview answer.** "We compute mutual information ourselves because sklearn's
version uses a k-nearest-neighbour estimator that adds random jitter to continuous
features to break ties, and takes a `random_state`. That makes the score
non-reproducible between runs. Our leakage findings are stored as evidence and cited
months later, and the evaluation harness compares precision and recall *across
detector versions* on the same labelled suite — both of those break if the number
moves on its own. The implementation is a contingency table plus three entropy calls,
and every value in the tests is checkable by hand."

**The specific column that becomes meaningless:** `dataset_findings.detector_version`.
Its entire purpose is to let you attribute a change in the findings to a change in the
detector. With a stochastic estimator, a difference between two runs might be the
detector or might be the jitter, and there is no way to tell which — so the column
records a version number that explains nothing.

**Why not Pearson correlation, the other obvious choice.** It measures *linear*
association between two numeric variables. It is undefined for a categorical feature,
and it is approximately zero for a perfect non-monotonic relationship. The single most
important leakage case — a categorical column restating the target under a different
encoding, `churn_status` for `churn` — has no meaningful coefficient at all. Pinned by
`test_a_nonmonotonic_relationship_is_detected_where_correlation_would_miss_it`, where
the feature determines the target exactly and Pearson is 0.000.

**Common mistakes.**
- Reimplementing a standard statistic for no reason. The justification here is a
  specific property (determinism) that the library version does not have; without such
  a property, importing is correct.
- Assuming any correlation measure will do. Correlation and mutual information answer
  different questions, and the leakage case is exactly where they diverge.
- Forgetting that MI needs discretisation, and that over-binning makes *every* column
  look informative — with one row per bin, mutual information is maximal by
  construction.

**Related questions.** Why is the score normalised by the *target's* entropy rather
than symmetrically? Why are missing values dropped pairwise rather than imputed?

---

## 2. A threshold relative to a computed noise floor

**Concept.** Mutual information estimated from finite samples is biased *upward*: two
genuinely independent columns still score above zero, because random fluctuation in a
contingency table looks like structure. So "is this score large" is not answerable by
a constant.

**Where it appears.** `_estimator_bias` in `src/app/ml/association.py` and
`_IDENTIFIER_NOISE_MULTIPLE` in `src/app/ml/leakage.py`. The first-order (Miller-Madow)
correction is `(Bx - 1)(By - 1) / 2n` for a table with `Bx` by `By` occupied cells over
`n` rows.

**Interview answer.** "An identifier has no causal relationship with anything, so the
question is never 'is this association large' — it is 'is it larger than chance would
produce'. That floor depends on how many bins and how many rows went into the estimate,
so a fixed threshold is wrong on some dataset size by construction. We compute the
bias analytically and require the score to exceed it by a factor. That turns '0.067
feels significant' into '0.067 is fifteen times the floor', which is a claim someone
can check."

**Worked example — the same score, two verdicts.** Suppose a customer key scores MI
0.067 against the target.

- **50,000 rows, 10 bins, binary target.** Floor ≈ 0.004. The score is ≈ 16× the
  floor, well past 2.5×, so `LEAKAGE_IDENTIFIER` fires — the key really is carrying
  cohort information it has no business carrying.
- **300 rows, same binning.** Floor ≈ 0.040. The same 0.067 is only ≈ 1.7× the floor,
  under 2.5×, so nothing fires — at that sample size, chance alone routinely produces
  a score that size.

What changed is the **row count** (and, in general, the bin count). Nothing about the
data's meaning changed; the *evidence* did.

**Common mistakes.**
- Treating an MI score as comparable across datasets of different sizes.
- Picking the multiple before having any example near the boundary — see §3 below,
  which is the mistake this project actually made.

**Related questions.** Why do the other three detectors use absolute thresholds?
(Because they are judging a feature's relationship to the target, where a large value
is meaningful in itself — not asking whether a column that *should* score zero is
scoring more than noise.)

---

## 3. A labelled suite is only evidence where it has examples

**Concept.** The most important limitation of a test suite is the region of the input
space it contains no example of. A threshold cannot be chosen from a suite that has no
case near that threshold.

**Where it appears.** `scripts/generate_leakage_suite.py`, dataset
`identifier_cohort_weak`, and the comment block at `_IDENTIFIER_NOISE_MULTIPLE`.

**What happened.** The finished detectors were run against the *real* week-0 churn
dataset, which plants three defects. Two were reported; the identifier leak was not —
it scored 2.97× the noise floor against a 3.0× threshold. The suite reported perfect
scores throughout, because its own identifier cases scored 20.6× (planted) and under
2× (innocent). Sweeping the threshold from 2.0 to 3.0 changed **nothing** in the
report, which is the signature of a suite that cannot answer the question being asked
of it.

**Interview answer.** "Our identifier detector missed a real dataset by a hair, and the
evaluation suite scored 100% while it happened — because every identifier case in the
suite was far above or far below the threshold, so the threshold was unconstrained by
evidence. We added a dataset sized by measurement to sit at the boundary, and only then
chose the threshold: 2.5, the midpoint of a measured gap between the worst innocent
identifier at 1.96× and the weakest genuine leak at 2.97×. Picking 2.5 first would have
produced the same number and none of the justification."

**The diagnostic worth remembering:** if changing a threshold does not change your
evaluation report, your suite is not measuring that threshold.

**Common mistakes.**
- Reading a perfect score as "the detector is correct" rather than "the suite did not
  disagree".
- Tuning the threshold to make one real case pass, instead of adding that case to the
  suite and then choosing with margin on both sides.
- Building a suite of only positive cases. Half of this one is clean on purpose: a
  detector answering "leakage" for every input would score perfect recall otherwise.

**Related questions.** Why is `LEAKAGE_HIGH_ASSOCIATION` left at precision 0.500
instead of tuned upward? (Because the limit is real — MI cannot separate its leaky case
at 0.36 from an honest feature at 0.50 — so the detector's *claim* was lowered to `info`
severity rather than the suite being weakened until the number looked good.)

---

## 4. Detector ordering as declared coupling

**Concept.** A registry normally implies independent members. Here each detector sees
the findings of those before it, which is real coupling — accepted deliberately, and
made visible rather than hidden.

**Where it appears.** `run_detectors` in `src/app/ml/leakage.py` passes
`prior_findings` into each successive context; `HighAssociationDetector` calls
`context.already_explained(column)`; `DEFAULT_DETECTORS` fixes the order; and
`test_suppression_depends_on_detector_order` asserts that order.

**Interview answer.** "Findings are read by a human, and two findings for one defect is
alert fatigue, not thoroughness. A date column caught by the temporal detector with
deterministic evidence would also be flagged by the catch-all as 'suspiciously
predictive' — true, and useless, because the cause is already named. So each detector
sees what the previous ones found and the advisory one stands down. The cost is that
detectors are no longer independent: they cannot run concurrently or out of order, and
reordering the tuple changes the output. We accepted that and pinned the ordering with
a test, so a reorder breaks the build rather than quietly degrading the panel."

**The distinction that matters.** Coupling that is asserted by a test is a design
decision. The same coupling with no test is a latent bug — the reorder happens during
some unrelated refactor and nothing notices.

**Common mistakes.**
- Arguing that the coupling does not exist. It does; the honest answer names it.
- Suppressing in the other direction — letting a weak advisory finding hide a
  deterministic one — which is why the sharp detectors run first.

**Related questions.** Where else in this repo does ordering carry meaning?
(`application/datasets.py`: ownership → extension → first-chunk → storage → row.)

---

## 5. Two racing uploads, and a bug this question found

*(Spaced repetition from phase 3 — and the session's most valuable answer, because the
wrong half of it was correct about the system and wrong about the code.)*

**The database race, which was answered correctly.** Both requests read
`next_version_number()` with no lock and both compute N+1. The unique index on
`(dataset_id, version)` arbitrates: the winner commits and returns 201, the loser's
commit raises `IntegrityError`, which `SqlAlchemyUnitOfWork.commit()` maps to
`ConflictError` and the edge renders as **409**. Locking instead would serialise every
upload to a dataset behind the slowest 100 MB transfer.

**The premise that was wrong.** The answer assumed both requests write "under separate
unique object keys". They did not. The key was derived from the version number:

```python
version_number = self._datasets.next_version_number(dataset_id)
key = f"datasets/{project_id}/{dataset_id}/{version_number}/raw.csv"  # the bug
```

`version_number` is precisely the value two racers agree on — that is the entire point
of the unlocked read. So both wrote to the **same** object, and S3 is last-write-wins:

```
T1  A reads next_version = 2
T2  B reads next_version = 2
T1  A PUTs bytes_A -> .../2/raw.csv
T2  B PUTs bytes_B -> .../2/raw.csv        (silently overwrites A)
T1  A INSERT (version=2, checksum=sha(A))  COMMIT -> 201
T2  B INSERT (version=2, ...)              -> 409
```

The surviving row records `checksum = sha(A)` while the object holds `bytes_B`.

**Why that is worse than the orphan the design chose.** `application/datasets.py`
documents storage-before-row on the grounds that an object with no row is sweepable
while a row with no object is unfixable corruption. This is a third case neither
anticipated: **a row pointing at the wrong bytes.** No constraint is violated, nothing
looks wrong, no reconciliation job can detect it — and "which exact bytes produced this
number", the guarantee the whole provenance model rests on, now has a confident wrong
answer.

**The fix.** Key the object on a UUID minted for *this attempt* rather than on the
version number:

```python
version_id = new_id()
key = f"datasets/{project_id}/{dataset_id}/versions/{version_id}/raw.csv"
```

Two racers now mint different UUIDs, so the loser's bytes land somewhere else entirely
and become an ordinary orphan — the failure ADR-007 chose and the reconciliation job
already sweeps. Applied to the first-upload path too, where collision is impossible
today only because `dataset_id` is freshly minted per call; one scheme is one thing to
reason about.

**Interview answer.** "Two concurrent version uploads deliberately race — we don't lock,
because locking would serialise every upload behind a 100 MB transfer, and the unique
index resolves it with a 409. The subtlety is that the object key must not be derived
from anything the racers agree on. We keyed it on the version number, which is exactly
the value both compute identically, so both wrote to the same object and the winning
row ended up describing the loser's bytes. Keying on a per-attempt UUID makes the
loser's upload a plain orphan instead."

**Common mistakes.**
- Reasoning about the database race and assuming the object store follows along. They
  are two systems with no shared transaction.
- Assuming "unique per version" and "unique per attempt" are the same thing. Under a
  race they are opposites.
- Writing the regression test and never checking it fails on the old code. This one was
  verified by restoring the buggy line and watching it go red.

**Related questions.** Why is the object written before the row rather than after? What
would a reconciliation job actually match on?

---

## Session scorecard

| # | Topic | Result |
|---|---|---|
| 1 | Deterministic MI vs sklearn | correct and complete |
| 2 | Noise floor vs absolute threshold | correct; worked example sound |
| 3 | Detector ordering as declared coupling | correct, including the conceded cost |
| 4 | Racing version uploads | **DB race correct; storage premise wrong — and the wrong premise was a real bug, now fixed** |
| 5 | Scoped finding deletion | correct and complete |

Four of five clean. The one gap was not a knowledge gap so much as a scope gap:
reasoning stopped at the database boundary when the operation spans two systems that
share no transaction. That is the same class as the week-4 material on at-least-once
delivery — whenever two stores are involved, ask what each one does independently.
