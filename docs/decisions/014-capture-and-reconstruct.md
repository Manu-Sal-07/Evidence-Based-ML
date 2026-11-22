# ADR-014 — Capture and reconstruct; never rewrite the user's code

**Status:** Accepted · 2026-11-23

## Context
To measure "your score with the leak removed" we must change one thing about the user's pipeline and nothing else: move a scaler inside the CV folds, move SMOTE inside the folds, split by entity, drop a column. The question is how.

## Options
1. **Rewrite the user's code** (AST edits or an LLM) and rerun it.
2. **Capture and reconstruct.** Run the user's code once under hooks that record what was fitted, how data was split and how it was scored. Build a canonical pipeline from the capture, replay it unchanged to check fidelity, then run every intervention through **our own fixed executor** on the captured objects.
3. Static analysis only.

## Decision
Option 2.

## Why
- AST rewrites break on the first unusual notebook. An LLM rewrite cannot be trusted to change *only one thing*, and an unreviewed LLM-written program that then executes is exactly what ADR-003 exists to prevent.
- Runtime capture works on any code that calls the sklearn-compatible API, whatever the code looks like.
- The fixed executor is ordinary, unit-testable code with a closed allow-list of interventions (`InterventionSpec`, `extra="forbid"`, the same pattern as `PlanSpec`).
- **The fidelity replay is the honesty mechanism.** If the unchanged replay does not reproduce the claimed score within 0.005, structural interventions are marked UNVERIFIABLE instead of guessed. The report always states how much of the pipeline was reconstructed.

## Consequences
- Hooks wrap splitters, CV helpers, search CVs, every estimator in `sklearn.utils.all_estimators()` plus the xgboost and lightgbm sklearn wrappers, imblearn's `fit_resample`, and the sklearn metric functions.
- **Honest limit:** feature engineering written in plain pandas *before* the first sklearn fit is baked into the captured frame and cannot be intervened on structurally. Findings there come from data checks and stay SUSPECTED unless a data-level intervention confirms them.
- Object identity breaks across `.copy()`, `.values` and `pd.concat`. Lineage is therefore matched on data fingerprints and row counts, and every structural finding must be confirmed by an intervention before it is reported as fact.
- The order of fixes changes each one's measured drop. The order is fixed and documented (preprocessing, resampling, split, columns), and the report gives both individual and cumulative drops.
- The capture artifact is a pickle, so how it is loaded is governed by ADR-015.

## Revisit when
Reconstruction coverage on real notebooks in the benchmark falls below the gate's 70% for reasons the hooks cannot fix.
