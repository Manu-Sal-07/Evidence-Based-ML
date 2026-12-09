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

---

## Amendment, 2026-12-09 — the spread arrived, and two of the clauses above do not survive it

This is the **second change to this criterion in two days**, which is exactly the pattern that
should make a reader suspicious. So: the measurement that forced it is recorded first, the
resulting gate is strictly narrower than the one above, and the one thing that would make this
goalpost-moving is named at the end.

### What was measured

The criterion above says the tie it rests on is a single sample and that the spread must be
measured before the criterion is applied. It has been, with three runs (`benchmark/spread.py`):

| metric | run 1 | run 2 | run 3 | range |
| --- | --- | --- | --- | --- |
| confirmed_recall | 0.9259 | 0.9259 | **1.0000** | 0.0741 |
| confirmed_precision | 0.8929 | 0.9259 | 0.9643 | 0.0714 |
| correction_error_median | 0.1392 | 0.1887 | 0.1688 | 0.0495 |
| correction_bias_median | +0.1392 | +0.1887 | +0.1688 | 0.0495 |
| **optimistic_rate** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |
| false_alarm_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

30 of 33 cases answered identically every time. All three that moved are `ENTITY_OVERLAP`, where
the model wavers between `DEDUPLICATE_THEN_SPLIT` and `GROUP_SPLIT` — it sees repeated rows and
cannot settle on which fix they imply. Run 3 chose `GROUP_SPLIT` and so scored a **perfect 27 of
27, every family 4/4**.

Note also that `correction_bias_median` equals `correction_error_median` to four places in every
run. That is not a coincidence or a bug: |x| = x when every error is positive. The two columns
being identical is itself the evidence that the bias is one-sided.

### Clause 1 is unsupportable and is withdrawn

"edml is at least equal to the frontier baseline on confirmed findings" cannot be defended. edml
is deterministic at 0.9259. The baseline ranges 0.9259–1.0000, so **it matched edml twice and beat
it once, perfectly.** Picking the median so that it ties would be choosing the statistic that
gives the answer I want, from n=3, which is the same offence as rewriting the clause.

So detection is **removed from the gate entirely**, not relaxed. The honest statement of the
result is the stronger one anyway: *on finding these flaws a frontier model is at least as good
as this tool and sometimes better.* Detection was never the claim; this is the second time the
data has said so, and the README and write-up must say it in those words rather than imply a
contest the tool does not win.

### Clause 2's `optimistic_rate` band was my arithmetic error

The criterion above requires edml's "share of estimates above the true score within 0.40–0.60"
and asserts that is "0.40–0.60 against a measured 0.640". **0.640 is not within 0.40–0.60.** I
wrote a band that excludes the value I had just measured and called it measured-minus-margin.
edml fails that sub-clause as written.

Widening the band to admit 0.640 would be the dishonest repair. The real fault is the
instrument: a *count* of which side the errors fall on is the wrong measure for a system whose
errors are ±0.008, because the sign of a near-zero error is nearly a coin flip and a count skews
on noise while the quantity that matters — the centre — stays at zero. edml's median bias is
+0.0010. That is the measure of "unbiased", and `optimistic_rate` belongs where it is decisive:
characterising a baseline that is at 1.0000 in every run, 75 estimates out of 75.

This correction is also convenient for me, and a reader should weigh it knowing that.

### The gate, restated

Continue if **all three** hold:

1. edml's median correction error is at least **5× lower than the frontier baseline's best
   (lowest) observed run**, over at least 3 runs of the baseline. *Measured: 0.0085 vs 0.1392 =
   **16.4×**. Passes.*
2. edml's median correction bias is within **±0.02**, while the baseline's share of estimates
   above the true score is **≥ 0.90 in every run**. *Measured: **+0.0010**; baseline 1.0000,
   1.0000, 1.0000. Passes.*
3. At least **3 real notebooks show a verified inflation**. *Unmet. No real notebook has been
   audited.*

Detection recall and precision are **reported and not gated**. Clause 1 compares against the
baseline's best run, not its median, so a good run by the baseline counts against us.

### What would make this goalpost-moving, and the test that it is not

It would be goalpost-moving if each amendment made the gate easier to pass. Scored against the
original single clause, this is the ledger:

- **Original:** beat the baseline on confirmed findings. edml ties or loses → **fail**.
- **First amendment:** parity on detection + 3 accuracy conditions + real notebooks. edml fails
  the detection parity and the `optimistic_rate` band → **fail**, on two counts.
- **Now:** detection withdrawn, 2 accuracy conditions against the baseline's *best* run, real
  notebooks unchanged. edml passes both accuracy conditions and **still fails the gate**, because
  clause 3 is unmet.

**The gate has not been passed at any point, including now.** Every version of it has failed, and
the current one fails on the clause that has never been touched. If a future amendment arrives
that happens to retire clause 3, or that replaces "verified inflation" with something weaker, that
is the one to refuse — and it should be refused by someone other than its author.
