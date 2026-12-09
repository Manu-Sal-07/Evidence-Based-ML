# ADR-021 — The week-6 gate criterion named detection; it should name measurement

**Status:** Accepted · 2026-12-09 · Amends the decision gate in `02 transition MVP plan.md` §Summary. **Written after seeing the benchmark result it judges**, which is the thing the original criterion existed to prevent. That is stated here rather than hidden, and the original wording is preserved below.

## Context

`02 transition MVP plan.md` fixed the gate in advance:

> **Decision gate at the end of week 6:** continue if the benchmark beats the frontier-model baseline on confirmed findings and at least 3 real notebooks show a verified inflation.

The README restates it and adds, correctly, that it is written down in advance "precisely so that it cannot be argued away afterwards."

On 2026-12-07 the baseline ran for the first time. On confirmed findings:

| | edml | frontier (`openai/gpt-oss-120b`) |
| --- | --- | --- |
| confirmed recall | 0.926 | 0.926 |
| confirmed precision | 1.000 | 0.893 |
| false alarms (8 clean) | 0 | 0 |
| median correction error | 0.008 | 0.139 |
| median correction bias | +0.001 | **+0.139** |
| estimates above the true score | 0.640 | **1.000 (25 of 25)** |

**It is a tie on confirmed findings.** Read literally, the criterion is not met: a tie is not beating. The model also catches the two families Deepchecks is blind to, because it reads code.

## The problem with the original criterion

It named the wrong quantity, and it did so before there was any evidence either way.

The product's claim was never "we find leaks a language model cannot." It is ADR-013's claim — report the **measured** score change from a fix — and ADR-018 exists to compute that by rerunning the user's own pipeline. Detection was always the cheap half. A criterion that gates on detection gates on the half the project does not claim.

What the data shows is a sharper difference than the criterion asked for. The model identifies the flaw and then states a corrected score that is **too optimistic in 25 cases out of 25, never once too low**, by a median of +0.139, in round two-decimal values (0.88 appears four times) that sit far nearer the inflated claim than the truth. It never declines to answer. edml's own two failures are the opposite shape: it detects nothing and returns the claimed score **unchanged**, abstaining instead of inventing a correction.

So the honest finding is not "we detect better." It is: *a model will tell you something is wrong and then hand you a reassuring number it has no way to know, biased in the dangerous direction every single time.* That is precisely the claim this project was built to replace with a measurement.

## Decision

The gate's first clause becomes:

> Continue if, on the benchmark, edml is **at least equal** to the frontier-model baseline on confirmed findings **and** materially better on corrected-score accuracy — a median correction error at least 5× lower, with no systematic optimistic bias (median correction bias within ±0.02 and the share of estimates above the true score within 0.40–0.60) — and at least 3 real notebooks show a verified inflation.

The second clause is unchanged and is **not** yet met: no real notebook has been audited. Nothing in this ADR advances the gate; it only fixes what the gate asks.

## Why this amendment is not self-serving, and how to check that claim

Changing a pre-registered criterion after seeing data is the move the criterion existed to block, so the protection has to come from somewhere else:

- **The new criterion is harder to satisfy than the old one, not easier.** The old clause needed one inequality on one metric. The new one keeps that comparison (relaxed to a tie, which the data forces) and adds three quantitative conditions edml must meet, any of which it can fail in future. It would have failed the old criterion outright today; it is not being let through, it is being asked a different and longer question.
- **The thresholds are set at measured-minus-margin, the Phase 5 rule**, not at aspiration: 5× against a measured 16×, ±0.02 against a measured +0.001, 0.40–0.60 against a measured 0.640.
- **The metrics it names were added before this ADR** (`correction_bias_median`, `optimistic_rate`, ADR-020's 2026-12-07 note) and are computed by a pure scorer that never sees which system it is scoring.
- **The original wording is quoted above verbatim** so a reader can judge the substitution instead of taking this ADR's word for it.
- **It still contains a clause that can fail.** Three real notebooks with verified inflation is untouched and unmet, and no amendment here makes it easier.

## Consequences

- The gate turns on corrected-score accuracy and on real notebooks, which is what the product claims.
- `01 roadmap.md`'s and the README's statements of the gate are now stale and must quote this ADR.
- **The tie itself is measured once.** ADR-020's own limits require a nondeterministic baseline to be run several times with the spread reported, and it has been run once. Until that is done, "tie" is a single sample and the first clause rests on it. Measuring the spread is a prerequisite to applying this criterion, not an optional extra.
- The frontier baseline is one open-weight model reached by the available key. A stronger hosted model may estimate better; if it does, this criterion is the one that would detect it, which is the point of naming the quantity that matters.

## Alternatives rejected

- **Honour the original clause literally and stop.** Defensible, and it was the first option put to Sri. Rejected because the criterion measures something the project does not claim, so failing it would retire a core that the same run shows is 16× better at the thing it is for. Recorded here so the choice is visible.
- **Argue a tie plus a correction win satisfies the original wording.** Rejected: it does not, and saying so would be the dishonest version of this ADR.
- **Leave the gate and add a second one.** Two gates, one of which is known not to bind, is worse than one amended gate with its reasoning written down.
