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
