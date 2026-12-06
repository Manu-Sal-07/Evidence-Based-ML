# ADR-020 — The benchmark: labelled cases, three systems, metrics fixed before results

**Status:** Accepted · 2026-12-05 · Decides what the week-6 gate means; proceeds on the assumptions stated to Sri (20-ish semi-synthetic cases, real notebooks reported separately, baseline run deferred until an API key exists)

## Context
The gate asks "does measuring a fix beat reading the code?". A benchmark can be made to say yes by choosing cases, definitions or baselines after seeing results. This ADR fixes them first.

## Decision
- **Cases** (`benchmark/cases.py`): notebooks built on real datasets that ship with scikit-learn (breast cancer, wine, digits), no downloads. A bug is planted by changing the *evaluation protocol* only; ground truth is the score of the same notebook with the protocol corrected, **computed** by `benchmark/build.py`, never typed. Families: fit-before-split, resample-before-split, entity overlap, time order, post-outcome column, duplicates across the split, two combined, and clean controls (the correct twin of each family). A planted bug that does not move the score by the case's `min_inflation` is not a usable positive and is reported by the builder.
- **Systems** see only a notebook path (and, for the language-model baseline, the reported score, equivalent to a saved cell output). They never see the truth.
  - `edml`: `run_audit`, no LLM.
  - `frontier`: a language model reads the source and the reported score and answers in a strict schema, using exactly the flaw vocabulary the tool can test. Its confidence "high" is scored as CONFIRMED, anything else as SUSPECTED. It runs nothing; its output is never executed (ADR-016).
  - `deepchecks`: the train/test validation suite on the notebook's own first split, recovered from edml's capture. It runs in its own virtualenv because its pins (scikit-learn < 1.6, numpy < 2) are incompatible with the project's.
- **Metrics** (`benchmark/score.py`, pure, unit-tested against hand counts): detection recall, confirmed recall, confirmed precision (an unplanted CONFIRMED flag counts against precision and is listed for human review), false-alarm rate on clean cases, median correction error (a system that gives no estimate is scored as having accepted the claimed score), error rate, median seconds. Errors are counted, never dropped.
- **Added after the first full run (2026-12-07):** median correction *bias* — the signed `estimate - true score` over cases that actually gave an estimate — and the share of estimates above the true score. Median correction error cannot distinguish a system whose estimates are noise from one that is wrong in the reassuring direction every time, and the first run showed that is exactly the difference between the two systems that do estimate. Both are reported and neither is gated: they are signed or two-sided quantities whose ideal value sits in the middle, so `regressions`' single better-direction cannot express them — a system that turned uniformly pessimistic would pass a lower-is-better gate while being just as wrong. Bias excludes the claimed-score fallback on purpose; including it would measure our own convention rather than the system's judgement.
- **Regression gate**: a recorded baseline per system; CI fails when a metric is worse than recorded by more than a margin (measured-minus-margin, the Phase 5 rule).

## Honest limits
- Semi-synthetic cases test the bugs the tool was built to find, on data where I know the answer. They say nothing about messy real notebooks; the real-notebook set (Week 6) is reported **separately** and must not be averaged into these numbers.
- Label noise is injected on some cases so that a leak can matter (a clean breast-cancer model scores AUC 0.99). That makes the cases easier to inflate than typical real data.
- The same person wrote the tool and the cases. The cases came *after* the tool's checks existed, so recall here is not a prediction of recall elsewhere. The first full pass already found a crash (an entity key of 30 columns), which is the kind of thing the benchmark is for.
- A single run per case; the language-model baseline is nondeterministic even at temperature 0 on some providers. If it is run, run it several times and report the spread.
- Deepchecks is given only the data split. A user who tells it which column is the date or the entity would get more; that is the point of an auditor, and also a fairness caveat.
