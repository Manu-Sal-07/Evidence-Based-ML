# ADR-018 — Interventions are measured as paired repeats; the verdict is a pure policy

**Status:** Accepted · 2026-12-04 · Extends ADR-014; applies the prime directive to the audit

## Context
A hypothesis ("the scaler was fit before the split") is a guess. The audit's claim is a *measured* score change, so something has to re-run the user's pipeline with the problem fixed, and something has to decide what the measurement is worth. Both are places where a plausible shortcut produces wrong verdicts: one run per side confuses seed luck with an effect; an LLM judging "does this look leaky" is the failure this product exists to prevent.

## Options
1. **Re-run both protocols at several repeats, paired by repeat index; judge the paired differences with a fixed rule in the parent.** The worker returns numbers, the policy is pure Python.
2. Subtract a re-run score from the claimed number once. Cheap, but a single seed-lucky claim becomes a "finding", and there is no interval.
3. Let the worker (or an LLM) return the status. Puts the verdict inside the process that unpickles untrusted objects, and makes it untestable as a table.

## Decision
Option 1.
- A repeat `r` shifts every integer `random_state` (user splitter, estimators, samplers) by `r`; repeat 0 is the user's own seeds. The user's protocol is **re-run**, not copied from the claimed number, so both sides are measured the same way.
- Interventions are an allow-list (`InterventionSpec`, `extra="forbid"`, bounded lists): move transformers / resampling into the folds, drop a column, group split, time split, deduplicate. Nothing from a notebook is executed; the engine only re-fits cloned estimators that were captured.
- `audit/judge/verdict.py` decides, from per-repeat scores only: **CONFIRMED** = 95% paired-t interval excludes zero **and** mean drop ≥ 0.01; **CLEARED** = interval's upper end < 0.01; **SUSPECTED** = otherwise; **UNVERIFIABLE** = could not be measured. The interval comes from `domain/significance.py` (`t_critical`, `paired_interval`), the same incomplete-beta code as the p-value, so test and interval cannot disagree.
- When repeats vary only the model's seed (a fixed, e.g. time-ordered, split) the interval says nothing about data-sampling noise, so CONFIRMED requires the *whole* interval to clear 0.01.
- The corrected score is **measured with all confirmed fixes applied together** (not a sum of single drops: fixes overlap).
- A structural fix is not measured against a replay that did not reproduce the claim (ADR-014); it is reported UNVERIFIABLE.

## Consequences
- Verdicts are reproducible and unit-testable as a table (`tests/unit/test_verdict_policy.py`); a notebook comment has no path into them.
- Cost: 10 repeats × 2 protocols per hypothesis; ~1 minute per fixture audit. Not yet optimised, not measured beyond that.
- **Known limits, stated rather than hidden:** the interval is over repeats of one dataset, not over datasets, so it bounds seed noise, not "would this generalise". Repeats = 10 is a default, not a tuned value. `fit_before_split`'s corrected score is 0.0142 from truth against a 0.02 tolerance, with 10 repeats of a single holdout. Nested CV, label permutation and adversarial validation are not implemented.
- **The fixtures' "true" scores carry seed noise too.** `fit_before_split` (300 rows, 300 features) has a 5-fold CV mean that varies with sd 0.025 per seed (30 seeds: 0.553–0.658, mean 0.614), and its recorded truth 0.5871 is a low draw. So the 0.0142 corrected-score error above is within the fixture's own noise, and the reference-pipeline test uses a measured 0.035 tolerance, not 0.02. This also means the Week-3 exit "within 0.02" is partly luck on small fixtures; the Week-5 benchmark should use larger datasets and report the truth's own spread.
