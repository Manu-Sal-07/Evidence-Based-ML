# ADR-028: Clause 3 met on a sample pre-screened for the leak; the gate passes

**Status:** Accepted · 2026-12-17 · Supersedes ADR-023's *failure* of clause 3, as ADR-026's
Consequences pre-registered. Does not amend the gate: all three clauses are unchanged word for
word from ADR-021.

**Read this first: the sample was chosen for the leak.** Clause 3 is met on notebooks
pre-screened, by a static rule fixed before listing (ADR-026), for resampling before the split.
The three inflations below show that **when a real notebook is inflated by that leak, edml runs
it, reproduces its claim, and measures the inflation**. They do **not** show how common inflated
notebooks are: on samples chosen to be representative (ADR-023's 12 tutorials, the Kaggle pilot's
11), edml found none. Two of the three also depended on fixes made after the notebooks were seen,
which ADR-026 allowed on stated conditions and required to be marked. Anyone quoting this ADR
should quote this paragraph with it.

## The gate (ADR-021), with the evidence

Continue only if all three hold:

1. edml's median correction error is at least 5x lower than the frontier baseline's best
   observed run. **Measured 16.4x (ADR-023). Passed.**
2. edml's median correction bias is within ±0.02 while the baseline's share of estimates above
   the true score is ≥ 0.90 in every run. **Measured +0.0010 vs 1.0000 in all three runs
   (ADR-023). Passed.**
3. At least 3 real notebooks show a verified inflation. **Met: 3**, from ADR-026's second sample
   (`docs/benchmark/kaggle-smote-sample.md`):

| Notebook | Claimed → corrected | Drop, 95% CI (10 paired repeats) | Replay error |
| --- | --- | --- | --- |
| ebrahimmerza/customer-churn-classification-ml-logre-xgboost | 0.8364 → 0.7746 | 0.0633 [0.0538, 0.0728] | 0.0000 |
| nitinchoudhary012/brain-stroke-prediction-99-accuracy † | 0.9616 → 0.9130 | 0.0471 [0.0430, 0.0512] | 0.0000 |
| sprakshith/stroke-prediction-beginner-s-guide † | 0.9393 → 0.8950 | 0.0394 [0.0325, 0.0463] | 0.0014 |

Each passed ADR-026's hand verification: (a) the resampler runs on every row before the split
that produces the claimed score, (b) the replay reproduced the claim within 0.005, (c) the
correction comes from moving only that step into the folds. `†`: depended on fixes made after
the notebook was seen (the Kaggle working directory, the legacy trace image of ADR-027, and the
sampler-hook fix it uncovered). Each fix is general, tested in Docker, and left the 33-case
benchmark unchanged.

## What else the sample showed

Of 16 audited: 3 INFLATED, 1 TRUSTWORTHY (correctly: that notebook resamples only its training
split), 12 UNVERIFIABLE. The UNVERIFIABLEs are the honest majority and their reasons are the
roadmap: claims that are a search's `best_score_` (2), steps without a data fingerprint (2),
notebooks that run in neither image (4), a replay 0.0062 off, an untestable transformer move, a
final fit not on the training partition, and no identifiable claim.

The sample also produced two corrections that matter more than the count:

- **A false TRUSTWORTHY, found and fixed.** In the legacy image the hooks traced no sampler (an
  imblearn test helper imported pytest; the failure was suppressed), and nitinchoudhary012 came
  back TRUSTWORTHY. The image build now fails if the hooks do not wrap one leak-carrying method
  per library (ADR-027).
- **An under-report, since fixed.** nitinchoudhary012 also fits a `ColumnTransformer` on every
  row before its oversampler, which the audit first did not flag (a row-count check confused by
  the oversampler). Fixed 2026-12-19; re-audited, that move is CLEARED (drop −0.0015), so the
  corrected score stands.

## Decision

**The week-6 gate passes.** ADR-023's conclusion that clause 3 was unmet is superseded; its
record of the 12 tutorial notebooks stands as data.

What this does **not** decide: the next destination. ADR-023 left that to Sri, and passing the
gate makes "continue the audit product" one of the options rather than the default. CLAUDE.md
§12 is updated to say so.

## Consequences

- The claim edml can now make, and only this one: *on real public notebooks that resample
  before splitting, edml reran the notebook's own pipeline, reproduced the score it printed, and measured inflations of
  0.039–0.063, each with a confidence interval excluding zero.*
- It cannot claim prevalence, and it cannot claim coverage of other leak kinds on real notebooks
  from this sample.
- The 12 UNVERIFIABLE reasons above are the measured
  backlog if the audit product continues.
