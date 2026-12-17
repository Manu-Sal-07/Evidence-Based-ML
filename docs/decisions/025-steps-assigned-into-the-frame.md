# ADR-025: Steps assigned into the frame are linked by value, in the sandbox

**Status:** Accepted · 2026-12-16 · Extends ADR-014 (capture and reconstruct) and ADR-018
(interventions). It does not change either rule: user code is never rewritten, and the
unchanged run must still reproduce the claim.

## Context

`df["Geography"] = enc.fit_transform(df["Geography"])` fits on every row, test rows included,
and writes the result into a column of a bigger frame. The trace links steps by data
fingerprint. A write into a frame produces a new frame whose fingerprint no event produced, so
the link breaks. Structural inspection still raised the hypothesis, through its row-count
fallback, but the plan could not include the step, and the finding was UNVERIFIABLE. Two of the
seven Kaggle notebooks that replay exactly ended UNVERIFIABLE for this reason alone
(`docs/benchmark/kaggle-pilot.md`). Since the 2026-12-16 amendment to ADR-018, an untested
hypothesis blocks TRUSTWORTHY, which made the gap matter.

## Options

1. **Trace the writes.** Patch pandas `__setitem__` and `concat` in the user's kernel. That
   patches a third library in user code, and it still misses `df.assign`, `.loc[...] =`,
   `np.column_stack` and every other way to build a frame.
2. **Link by value.** The analysis worker refits each candidate step on its captured input and
   looks for its output among the model's input columns.
3. **Leave it UNVERIFIABLE.** Honest, but it blocks a verdict on the commonest preprocessing
   shape on Kaggle.

## Decision

Option 2.

- **The plan proposes; the sandbox decides.** The plan lists candidate chains
  (`ReconstructionPlan.column_chains`). A candidate is a step fitted on all rows before the
  split, not already traced by fingerprint: a `fit_transform`, or a `fit` followed by a
  `transform` of the same object. Candidates are linked where one step's output is the next
  one's input (scaler then PCA, TF-IDF then PCA).
- **A chain is used only if its recomputed output *is* some of the model's input columns.**
  Every output column must equal exactly one input column (exactly for integers and strings,
  to 1e-9 for floats). Columns may not be claimed twice, and constant columns never match. This
  check also proves that rewriting those columns reproduces the user's own frame.
- **The fix** (`MOVE_TRANSFORMERS_INTO_FOLDS`) fits each chain on the training fold only,
  transforms every row, rewrites the columns, then fits the model. For `LabelEncoder`, a
  category the training fold never saw gets the code -1. That is what a fold-safe encoder does,
  and it is part of the fix being measured. The user's own run is never altered.
- **Refused with a reason:** chains whose input was not captured, whose output is not found or
  is ambiguous, or that raise when refitted. Also moving them together with deduplication or
  resampling before the split, because both change rows the captured input still has.

## Consequences

- `tests/unit/test_column_steps.py`. Label encoders written into the frame are measured and
  CLEARED. A supervised projection (LDA over 250 noise columns) written into the frame is
  **CONFIRMED** as a leak. Before this change it could only be UNVERIFIABLE, so this is new
  detection, not just new coverage. A scaler-then-PCA chain is moved as one. An output that was
  never used stays UNVERIFIABLE with its reason. Each audit-level test was checked to fail on the
  code before this change.
- **Not covered:** a step whose output reached the frame through arithmetic (`df["r"] =
  a / b` of a transformed column), and a `fit` on all rows followed by a `transform` of a
  different input. Neither matches, so both stay UNVERIFIABLE.
- The reference pipeline (`report/reference.py`) does not yet write these steps into its
  corrected code. Verdicts and corrected scores do not depend on it.

## Amendment 2026-12-17: partial moves, fit mode, densified links

The first version reported a false CLEARED on a real notebook (`docs/benchmark/kaggle-pilot.md`,
addendum 2026-12-17). Four changes:

- **A partial move is never a test.** If any candidate step cannot be matched, the finding is
  UNVERIFIABLE and lists every unmatched step with its reason. Moving some steps can only
  under-correct, so it must not CLEAR the hypothesis. (It could in principle still CONFIRM; not
  built, because nothing needs it yet.)
- **Fit mode by value.** Each chain is refitted with `fit_transform` and, failing a match, with
  `fit` then `transform`; the mode that reproduces the user's columns is kept and used inside the
  folds (`fit_transform` on the training rows, `transform` on the rest). Randomized PCA differs
  between the two by ~1e-2.
- **Densified links.** A chain whose output is not in the frame is joined to a later chain whose
  captured input equals that output made dense (`.toarray()` between TF-IDF and PCA).
- **Fewer false candidates.** A step whose output some other traced call consumed (another
  target's split, another model's fit) is not a candidate: its lineage is known, and had it fed
  this model it would already be traced as a pre-split step. Without this, the partial-move rule
  turned a per-target leak from INFLATED into UNVERIFIABLE.

Tests: `test_tfidf_densified_into_randomized_pca_is_moved_not_skipped` and
`test_a_partial_move_is_never_reported_as_tested`, both failing on the first version.
