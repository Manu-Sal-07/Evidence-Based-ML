# ADR-024: Replay hand-written fold loops and per-target means

**Status:** Accepted · 2026-12-16 · Widens ADR-014's reconstruction scope. ADR-014's method is
unchanged: capture and reconstruct, never rewrite user code, replay within 0.005 or UNVERIFIABLE.

## Context

The Kaggle pilot (`docs/benchmark/kaggle-pilot.md`) audited 11 candidates. The commonest reason a
notebook could not be replayed was not a missing library, but an evaluation written in a shape the
reconstructor did not know:

- **A hand-written fold loop**, `for tr, va in splitter.split(X, y): fit; score`, then the mean.
  It appears in 16 of the 30 pilot notebooks. edml replayed only `cross_val_score` and
  `train_test_split`.
- **One model per target, then the average.** Multi-label competitions score each label and
  report `np.mean(scores)`. Two of the four steel-plate notebooks do this.

## Decision

Both shapes are reconstructed into the shapes edml already replays. No new replay engine is added.

1. **A fold loop is the `cross_val_score` call it is equivalent to.** A top-level `.split()`
   captures the splitter (deep-copied) and its X, y and groups in `record_cv`'s shape (a `fold:`
   item). The plan adds the model the loop fits (`final_seq`) and the loop's metric with its
   allow-listed arguments, turned into a scorer by `make_scorer`. The replay, the interventions
   and the data checks then run their existing cross-validation path through one helper,
   `replay.cv_item`. Preprocessing *before* the loop becomes `pre_split_seqs`, which is what the
   structural fixes move into the folds.
2. **A per-target mean is a list of ordinary plans** (`ReconstructionPlan.targets`). Each target's
   plan is found exactly as a single claim would be. The replay and each intervention repeat score
   every target and average them, so the measured drop is a drop in the number that was claimed.
3. **The claim is identified structurally, never by closeness alone.**
   - A fold loop's mean is a candidate only when one validation score per fold is found. Validation
     folds are told apart from training folds by row count: about n/k rows, or n/(k+1) for
     `TimeSeriesSplit`.
   - A per-target mean is a candidate only when its scores are on distinct targets over the same
     rows (distinct y fingerprints, equal row counts), and the printed number must be the mean
     rounded to the precision it was printed with (3 or more decimals). The usual ±0.005 is not
     enough here: among dozens of printed fold scores, some window averages to within 0.005 of some
     printed number by chance, and a claim nobody made would then "reproduce" exactly.
4. **Refused, not guessed:**
   - A loop that fits a preprocessing step *inside* each fold. The replay would skip it, so the
     plan refuses it with that reason, and the fidelity check is not asked to catch it.
   - A `.split(X)` called without y (no full target to replay against).
   - A per-target mean any of whose targets cannot be planned.

## Two pre-existing gaps fixed on the way

- **`.split` was patched only where a class defines it.** `KFold` and `RepeatedStratifiedKFold`
  inherit theirs, so the two commonest splitters were never traced. It is now patched on the
  defining class found through the MRO, as the estimator methods already were. A consequence is
  that seed-varied stability runs now also shift these splitters' integer seeds, which is what
  that mechanism always intended.
- **The holdout path tried only the first `train_test_split`.** It now uses the latest split
  before the claimed metric that the final fit's data traces back to. A notebook that splits once
  per target could otherwise only ever replay its first target.

## Options rejected

- **Replay the loop body itself.** That would execute user code outside the trace run, which
  ADR-016 confines it to.
- **Record the per-fold index arrays and replay them.** Exact, but the splitter object regenerates
  the same folds from its own seed, and a splitter seeded with `None` cannot be reproduced either
  way: it becomes a divergence, which the fidelity check reports as UNVERIFIABLE.
- **Match a mean by closeness (±0.005) like single scores.** Rejected for the coincidence reason
  above.

## Consequences

- Verified by `tests/unit/test_fold_loop.py` and `tests/unit/test_target_means.py`: real traces
  and real replays, including a SMOTE before a fold loop and a feature selector repeated per
  target, both CONFIRMED. Each behaviour test was checked to fail on the code before this change.
- Not supported yet: steps fitted inside the loop, and early stopping on the validation fold (the
  model sees the fold it is scored on). Both remain UNVERIFIABLE, with their reason.
- The fidelity check is still the final word. A loop reconstructed wrongly diverges, and the
  result is UNVERIFIABLE, never a wrong verdict.
