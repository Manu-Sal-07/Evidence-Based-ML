# Phase 16 — Audit pivot, Week 0: golden fixtures, the red test, and two reviews

> **MODEL ANSWERS written by a sub-agent at Sri's request; Sri has not yet attempted these. Read, then self-test by covering the answer.**

Companion to the Week 0 quiz (2026-12-04). Format per `CLAUDE.md` §11: Concept → Where it appears → Interview answer → Common mistakes → Related questions. Questions 1–3 are about Week 0; 4–5 are spaced repetition from phases 9 and 2.

---

## 1. Why selection fitted before the split inflates a score, and a scaler barely does

**Concept.** A transformer fitted on all rows leaks only as much as it *learns from the data*. A scaler learns two numbers per column (mean, standard deviation); they are stable summaries, and no single row's label can move them. A supervised selector like `SelectKBest(f_classif)` learns **which columns to keep by looking at the labels**. If the test rows' labels took part in that choice, the test set has already influenced the model.

**Where it appears.** `tests/audit_fixtures/audit_fixture_defs.py`, `FIT_BEFORE_SPLIT`: `make_classification(n_samples=300, n_features=300, n_informative=5, ...)` (line ~142), then `StandardScaler().fit_transform(...)` and `SelectKBest(f_classif, k=20).fit_transform(X_scaled, df["churned"])` (lines ~154–155) *before* `train_test_split`. The corrected twin puts all three in one `make_pipeline` (line ~172). Measured: claimed 0.7985 vs true 0.5871 (+0.21). The docstring at the top of the file explains why the plan's scaler-only fixture was replaced.

**Interview answer.** "A scaler fitted before the split leaks almost nothing: it only learns means and variances, which don't encode labels, so the measured drop is about 0.00 and a tool would correctly clear it. Feature selection is different because it reads the target. With 300 features, only 5 informative and 300 rows, some noise columns correlate with the label by chance, and selecting on all rows picks those columns using the test labels too. The model then scores well on the test set for reasons that won't hold on new data. So the dangerous ingredient is wide, small data plus a transformer that sees `y`."

**Common mistakes.**
- Saying "any fit before the split is leakage, so all of them inflate equally." True in principle, false in magnitude, and the magnitude decides whether the audit can CONFIRM it (the rule needs a drop of at least 0.01 with a CI excluding zero).
- Blaming the dataset size alone. With 300 rows and 10 features, selection before the split would leak little; the 300 *features* are what give chance correlations room to win.

**Related questions.** Which of the plan's other checks (resampling, target encoding) behave like selection (they use `y`) and which like a scaler? Why does a target encoder rank above `StandardScaler` for leakage risk? (see phase 9 §1)

---

## 2. Why computed ground truth beats typed ground truth

**Concept.** A benchmark's truth must be derived by a procedure independent of the system under test, and re-derivable by anyone. A number typed into a file is an unaudited claim that can silently go stale.

**Where it appears.** `tests/audit_fixtures/build_audit_fixtures.py::measure` runs the notebook as written for `claimed_score`, then runs `setup_cells + corrected_code` for `true_score`, and writes `truth.json`. `tests/audit_fixtures/test_audit_fixtures.py` then (a) fails if a notebook on disk differs from its definition (`test_notebook_on_disk_matches_its_definition`), (b) re-measures and fails if truth drifts beyond 0.005 (`test_recorded_truth_is_reproducible`), and (c) fails if a buggy fixture doesn't inflate by at least `min_inflation` (`test_each_planted_bug_really_inflates_the_claim`).

**Interview answer.** "I compute the true score by running the same model on the same data with exactly the planted problem removed, so the truth comes from the bug-free twin, not from my opinion. If I had typed numbers, two things go wrong: I could pick a number the tool happens to hit, so the gate passes while the tool is wrong; and if someone later edits a fixture's data or seed, the typed number is silently stale and the gate either fails for no reason or passes for no reason. Computing it ties the number to the code, and a test fails on any drift."

**Common mistakes.**
- Thinking a fixed `truth.json` is enough. Without the reproducibility test it is just a typed number that happens to have been generated once.
- Using a tolerance so loose it hides real drift. The 0.005 reproducibility tolerance allows OS/BLAS last-digit noise but nothing larger; the 0.02 *gate* tolerance is a different number, for the tool's corrected score.

**Related questions.** Two fixtures (entity overlap, time leak) use a different corrected *split* from the other four. Why must the tool use the same protocol the truth used for the 0.02 comparison to mean anything? What would make `time_leak`'s truth less stable than the others?

---

## 3. Why the red test got its own marker and a non-blocking CI job

**Concept.** A deliberately failing test is only safe if it cannot be confused with a real regression, and a hard gate must stay trustworthy. Mixing a known red into a gate trains people to ignore red.

**Where it appears.** `tests/acceptance/test_audit_golden.py` has `pytestmark = pytest.mark.audit_acceptance`. In `.github/workflows/ci.yml`: the unit job selects `not integration and not acceptance and not audit_acceptance` (line ~45); the platform's `acceptance` job is a hard gate (its comment says `continue-on-error` was removed in week 11); and a separate `audit-golden` job (line ~68) has `continue-on-error: true` with a comment saying to delete that one line when it goes green in week 3.

**Interview answer.** "If I'd put the audit test under the existing `acceptance` marker, that job, which has been a hard gate since week 11, would go red on every push until week 3. Then a real regression in the platform's golden path would look identical to the known red and get ignored. So the audit test has its own marker, is excluded from the unit job, and runs in its own job marked non-blocking. The test still runs on every push, so I see it, and flipping it to a hard gate in week 3 is a one-line deletion."

**Common mistakes.**
- Skipping or `xfail`-ing the test to keep CI green. That hides it; a strict `xfail` would also hide *which* assertion is failing.
- Forgetting to exclude the new marker from the unit job. Then the "non-blocking" job is pointless because the unit job still fails.

**Related questions.** What is the risk that `continue-on-error` is never removed? (Add a week-3 checklist item; the comment in the YAML is the only reminder.) How is this the same pattern the platform's golden path used before week 11?

---

## 4. (Phase 9 revisit) The executor's unfitted-`Pipeline`-per-fold vs the fixture's bug

**Concept.** Same leakage lesson, seen from the other side: `ml/training.py` is the *correct* shape; the `fit_before_split` notebook is the *incorrect* shape the audit exists to catch.

**Where it appears.** `src/app/ml/training.py`: the fold loop builds a new `Pipeline(steps)` per fold (line ~504, comment ~500 "One `Pipeline` per fold, refitted from scratch"), and the preprocessing builder returns the `ColumnTransformer` *unfitted* so the caller must place it in a pipeline (docstring ~226). Contrast `FIT_BEFORE_SPLIT.evaluation_cells`: the scaler and selector are fitted once on the whole frame. The corrected twin is the same thing `training.py` does: `make_pipeline(StandardScaler(), SelectKBest(...), LogisticRegression(...))` under `cross_val_score`. See also `docs/learning/phase-09-sandbox-and-training.md` §1.

**Interview answer.** "My own executor fits preprocessing inside each fold on a fresh pipeline, so each fold's test rows never touch the fitted parameters. The audit's fixture does the opposite: it fits the scaler and selector on every row, then splits. The audit's intervention for it is literally to rebuild the pipeline the way `training.py` does and re-score. That also explains why the product can't tolerate its own executor leaking: it would produce false verdicts while claiming to catch them."

**Common mistakes.**
- Believing `cross_val_score` protects you. It only does if you pass the whole pipeline; passing pre-scaled or pre-selected features reproduces the bug (the fixture's `X_selected` is exactly that).
- Thinking this applies to scalers only; selection and resampling are the high-impact cases (this phase's fixtures show +0.21 and +0.24).

**Related questions.** What is different for resampling (SMOTE) than for a transformer? (Synthetic test rows are interpolated from training rows, so the test set contains near-copies of training points.)

---

## 5. (Phase 2 revisit) Refresh-token reuse detection: why a user is logged out everywhere

**Concept.** Refresh tokens rotate: each is single-use and replaced by a new one in the same *family* (one login session). If a used token is presented again, either the thief or the victim is replaying it, and the server cannot tell which, so it revokes the entire family.

**Where it appears.** `src/app/application/auth.py`, `AuthService.refresh` (lines ~126–170): `if stored.used_at is not None:` then `revoke_family(stored.family_id)`, an `auth.refresh_reuse_detected` audit row, `self._uow.commit()` **before** `raise AuthenticationError`. A normal refresh calls `mark_used(...)` and issues a new token in the *same* `family_id` (line ~169). Full notes: `docs/learning/phase-02-auth-idor.md` §1.

**Interview answer.** "Walk it through: an attacker steals the cookie and refreshes first, so the server marks the stolen token used and issues a new pair to the attacker. When the real user next refreshes with the same old token, the server sees `used_at` already set. That is a replay, so it revokes every token in that family, records an audit row, commits so the revocation survives the failed request, and returns a generic 401. Both the attacker's new token and the user's session die, which is why the user sees 'logged out everywhere': the server can't know which holder is legitimate, so it fails safe and forces a fresh login."

**Common mistakes.**
- Expecting a distinct 'token reused' error. The code raises the same generic `AuthenticationError` for every failure on purpose, so no failure mode is distinguishable.
- Thinking the exception handler rolls back uncommitted writes. The rollback comes from `get_session`'s `finally`; the explicit commit is what makes the revocation durable.
- Assuming it is a bug when a flaky client double-submits a refresh and gets logged out. It is the designed trade-off: false positives cost one login, false negatives cost a stolen session.

**Related questions.** What if two browser tabs refresh at the same instant with the same token? (One wins; the other looks like a replay. Think about how a grace window would weaken the guarantee.) Why is the audit row's `actor_user_id` `None`?
