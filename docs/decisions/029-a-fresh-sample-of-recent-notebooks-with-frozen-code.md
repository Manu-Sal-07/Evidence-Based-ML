# ADR-029: A fresh sample of recent notebooks, audited with frozen code

**Status:** Accepted · 2026-12-19 · Pre-registered: written and committed before any notebook in
this sample was listed or downloaded. Results are appended to
`docs/benchmark/kaggle-recent-sample.md` only after the run. Does not amend the gate (ADR-021),
which ADR-028 recorded as passed.

## Context

ADR-028's three verified inflations carry two stated weaknesses:

1. **Two of the three depended on fixes made after the notebooks were seen** (the Kaggle working
   directory, the legacy image, the sampler-hook fix). ADR-026 allowed that, on conditions, but a
   reader is right to ask whether edml finds inflations it was not tuned on.
2. **The notebooks were old.** Sorted by votes, they were mostly 2021–2023 work, and 10 of 16
   failed on library APIs since removed.

Sri, 2026-12-19: try recent notebooks, "so here we don't face the older library issue and we can
benchmark with new and current world." Recent *competition* notebooks were already tried (the
Kaggle pilot: top Playground notebooks, 0 INFLATED in 11) and suit the question poorly: their
headline is a leaderboard score on hidden labels, and their authors rarely make this mistake.
Recent notebooks on *datasets* are written by learners, report their score in the notebook, and
run on today's libraries.

## Decision

Audit a sample of recently run notebooks with the code **frozen**: no fix of any kind between the
first audit and the last. This is a replication of ADR-026's sample 2 on unseen, current
notebooks, not a new gate.

### Sampling rule (fixed before looking)

- **Datasets:** `fedesoriano/stroke-prediction-dataset`, `blastchar/telco-customer-churn` (as in
  sample 2), and `mathchi/diabetes-data-set` (768 rows, ~35% positive). A dataset whose files are
  forbidden through the API is dropped and the drop recorded, as Pima was in sample 2.
- **Listing:** `kaggle kernels list --dataset <d> --sort-by dateCreated --page-size 100 -v`,
  pages 1–3, official API only.
- **Recent:** `lastRunTime` on or after **2026-09-20** (the 90 days before this ADR). This is the
  last time Kaggle ran it, so it ran on Kaggle's current image.
- **Not seen before:** any kernel already in sample 1 or 2 is skipped.
- **Pre-screen:** identical to sample 2 (ADR-026's amendment): pattern (A) or (B), then the
  protocol, libraries, network, replayable-shape and data checks. Every exclusion is counted
  with its reason, and so is the number of recent Python notebooks that resample at all, so the
  screen's own counts say something about how common the pattern is among recent work.
- **Audit:** the first 20 that pass, newest first, alternating between datasets, in Docker
  through `DockerEnvironments` exactly as `edml audit --docker` runs it.

### Frozen code

- The audit runs at the commit that is `HEAD` when the first audit starts; the results record it.
- **No fix during the run.** A bug found mid-run is written down and fixed afterwards. The table
  keeps the frozen-code verdict; a post-fix re-audit, if any, is reported in a separate column
  and does not replace it.

### Verification (by hand)

- **Every CONFIRMED finding:** ADR-026's conditions (a) pattern on the path to the claim,
  (b) replay within 0.005, (c) correction from that step alone.
- **Every TRUSTWORTHY verdict, too.** A false TRUSTWORTHY is the most damaging error this tool
  can make, and sample 2 produced one (fixed in ADR-027). Each is read by hand: does the notebook
  leak in a way the audit should have measured?

## Consequences

- What this sample can show: whether edml, **untouched**, verifies inflations in notebooks it has
  never seen, written against current libraries; and how often recent learner notebooks on these
  datasets resample before splitting at all (from the screen's counts).
- What it cannot show: prevalence among notebooks in general (the pre-screen still selects for
  the leak), or anything about leak kinds other than resampling.
- Any outcome is reported, including zero: a frozen-code result that finds nothing is evidence
  too, and the UNVERIFIABLE reasons are the backlog.
