# ADR-026: Clause 3 retried on a sample pre-screened for a leak pattern

**Status:** Accepted · 2026-12-17 · Revisits ADR-023 under its own "Revisit when" clause ("a
materially different approach to clause 3"). It does **not** amend the gate: clause 3's bar,
*at least 3 real notebooks show a verified inflation*, is unchanged word for word. Pre-registered:
written and committed before any notebook in this sample was listed or downloaded. Results are
appended to `docs/benchmark/kaggle-smote-sample.md` only after the run.

## Context

Clause 3 failed twice on samples chosen for being *representative*: 12 tutorial notebooks
(ADR-023) and the top-voted notebooks of three Playground competitions (the Kaggle pilot,
0 INFLATED in 11). Those samples answered "how often are popular notebooks inflated?" — rarely,
as far as edml can measure. Clause 3 asks a different question: **when a real notebook is
inflated, does edml verify it and measure by how much?** A sample where inflation is rare cannot
answer that, however large.

Sri, 2026-12-17: "don't give up … we should achieve our final goal", with a free hand to plan.

## Options

1. **Accept ADR-023 and stop.** Honest, but it leaves clause 3's actual question unasked.
2. **Weaken clause 3** (count SUSPECTED, or fewer notebooks). Refused: ADR-021 names exactly this
   amendment as the one to refuse.
3. **Same bar, a sample where the question can be answered.** Pre-screen public notebooks for a
   leak pattern that is known to inflate scores, by a static rule fixed now, then let the audit
   decide. The pre-screen raises suspicion only; it decides nothing.

## Decision

Option 3, with the selection bias stated rather than hidden: **a result on this sample shows
that edml verifies and corrects real inflations; it says nothing about how common they are.**

### The pattern

Resampling before the split (`SMOTE(...).fit_resample(X, y)` and then `train_test_split`). Chosen
because it is the leak with the most reliable inflation: synthetic rows interpolated from a test
row's neighbours land in the training set. The benchmark confirms it 4 of 4
(`RESAMPLE_BEFORE_SPLIT`), and it is a common learner mistake on imbalanced data. It is chosen
for being *detectable and measurable*, not because any particular notebook is known to have it.

### Sampling rule (fixed before looking)

- **Listing:** `kaggle kernels list --search smote --language python --kernel-type notebook
  --sort-by voteCount --page-size 100`, page 1: the 100 most-voted Python notebooks matching
  "smote". Official API only. No substitutions.
- **Static pre-screen, on code cells only, read as JSON (no execution):**
  1. **Pattern:** a `.fit_resample(` call appears, in cell order, before the first
     `train_test_split(`, `cross_val_score(`, `cross_validate(` or `.split(` call.
  2. **Protocol, libraries, network, replayable shape:** the Kaggle pilot's checks 1–4, now
     counting a hand-written fold loop as replayable (ADR-024).
  3. **Data:** every dataset source in the kernel's metadata downloads through the API, is at
     most 500 MB, and has at most 250,000 rows in the file the notebook reads (the capture's
     `MAX_ROWS`; above it, the capture subsamples and replay cannot reproduce the claim).
- **Audit:** the first 20 notebooks that pass, in vote order, are audited in Docker with the
  code as committed when the run starts. Each exclusion is counted with its reason.
- **Verification, per CONFIRMED finding, by hand:** (a) the pattern is really in the code, on
  the path that produced the claimed score; (b) the replay reproduced the claim within 0.005;
  (c) the corrected score comes from moving only that step into the folds. A CONFIRMED that
  fails any of these is reported and not counted.

### Fixes made during the run

Allowed, because the pilot showed real notebooks expose real gaps. Each must be general (no
notebook names in code), tested, leave the 33-case benchmark unchanged, and be followed by a
re-audit. The results table marks every verdict that depended on a fix made after the notebook
was seen.

## Consequences

- Clause 3 is met if at least 3 notebooks have a verified CONFIRMED finding (→ INFLATED). Then
  ADR-023's failure is superseded by a new ADR stating all three clauses, with this sample's
  bias in its first paragraph.
- If fewer than 3, ADR-023 stands, and this ADR records the second honest attempt.
- Notebooks and data stay local and uncommitted; references are recorded so the sample can be
  re-pulled.

## Amendment 2026-12-17: sample 1 yielded nothing; sample 2 pre-registered

**Sample 1, as run** (details in `docs/benchmark/kaggle-smote-sample.md`): `--language python`
is rejected by the API ("Not found"), so the listing ran without it and language was taken from
each kernel's metadata. `--kernel-type notebook` was accepted but not applied. Of the 100
listed: 66 R / R Markdown, 34 Python (33 `.py` scripts, mostly 2017–2019). **0 passed the
pattern check**: where a Python notebook resampled at all, it did so after its first split, or
with the pre-0.4 `fit_sample` name (13), which the rule does not count and the image's imblearn
no longer has. No notebook was audited, so nothing below is informed by an audit outcome; it is
informed only by the listing's mechanics failing.

**Sample 2 (fixed before listing):**

- **Listing:** `kaggle kernels list --dataset <d> --sort-by voteCount --page-size 100 -v`, for
  `fedesoriano/stroke-prediction-dataset` (5,110 rows, ~5% positive) and
  `blastchar/telco-customer-churn` (7,043 rows, ~26% positive). Chosen for being small,
  imbalanced binary-classification datasets with one CSV, where resampling is a common move;
  not for any knowledge of their notebooks, none of which has been opened. A third,
  `uciml/pima-indians-diabetes-database`, was dropped because its files are forbidden through
  the API.
- **Language:** from each kernel's metadata (`python` only).
- **Pattern, widened, still static:** (A) a `.fit_resample(` before the first split/CV call, as
  in sample 1; **or** (B) a `.fit_resample(` followed later by a `cross_val_score(`,
  `cross_validate(`, `GridSearchCV(`, `RandomizedSearchCV(` or `.split(` call: cross-validating
  on resampled rows. The audit, not the pattern, decides whether (B) inflates the claimed score.
- **Then** checks 1–4 and the data check as in sample 1. **Audit** the first 20 that pass,
  alternating between the two datasets in vote order. Verification rules unchanged.
