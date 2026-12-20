# Backlog — set aside while the focus is serving (Sri, 2026-12-20)

The current direction is **serving**: making edml installable, usable and demonstrable. Benchmark
rounds are paused. The six rounds from ADR-030 to ADR-035 all agreed, so another sample would
not change the conclusion. The items below were found and recorded, and are deliberately not
being worked on now. Each one names where it came from.

## Serving (the current focus, in order)

1. **Installable edml.** DONE 2026-12-20 (ADR-036, `edml setup`). Originally: `pip install` / `uv tool install`, a `edml` entry point that works outside
   this repository, and a check that the trace images are present with a clear message when not.
2. **README walkthrough.** `edml audit FOLDER --docker` on a real repository, with the verified
   cases as worked examples:
   - hotel bookings, 0.852 → 0.781 (ADR-034);
   - heart.csv, 1.00 → 0.81 (ADR-032);
   - the three Kaggle SMOTE cases (ADR-026).

   The honest pitch: "does the reported score survive when each suspected problem is fixed, and
   by how much".
3. **Fast duplicate pre-check.** A few-second "X% of your test rows also appear in training"
   report before the full audit. This is the commonest real problem found (ADR-032, 034, 035).

## Set aside: audit coverage

- **Training reached only from a web endpoint** (108 agent repositories with no entry point,
  ADR-035). Reaching it would need edml to invent the call, which ADR-014 forbids. Revisit only
  with a new decision.
- **Network use missed by the screen** (5 cases, ADR-035). Widen `NEEDS_NETWORK`, for example a URL
  passed to a loader, or `fetch_openml` with no cache.
- **The 12 UNVERIFIABLE reasons of ADR-028.** This is the measured backlog for the audit engine.
- **Replay diverged** (2 cases in ADR-035, plus `deveshpatwa` in ADR-032). Find out why before
  trusting any future fix.
- **Package-relative imports.** A file that runs only as `python -m pkg.mod` (1–3 per round). Run
  such a file as a module when its folder is a package.
- **A repository with its own `app/audit`.** It still collides with edml's hooks. No case has
  been seen; renaming edml's top-level package is the real fix if one appears.

- **Flaky Docker test.** `test_a_notebook_over_budget_is_stopped_and_the_container_is_gone`
  checks that no `edml-trace-*` container exists anywhere, so another test's container still being
  removed can fail it. It failed once in the full run on 2026-12-20, then passed alone and in a full
  Docker rerun. Filter on the run's own container name instead.

## Set aside: benchmark

- Reruns of the 7 ADR-035 cases these fixes address, to measure their effect. This is a
  separate, small, post-hoc report that must not be counted as a new sample.
- Saved-model scoring (`.pkl`/`.joblib` in a repository). This asks a different question and was
  rejected for now in ADR-035.

## Set aside: platform (frozen since ADR-013)

These are already listed in `01 roadmap.md`'s Deferred list: OpenTelemetry, the orphaned-object
sweeper, `ToolGateway`/`PolicyEngine`, the Trust Report and share links.

## Learning loop

- The end-of-session quiz has been skipped since the ADR-030 round. ADRs 016–035 need one or two
  catch-up sessions: sandbox mounting, caller-following, pre-registration and frozen-code runs.
