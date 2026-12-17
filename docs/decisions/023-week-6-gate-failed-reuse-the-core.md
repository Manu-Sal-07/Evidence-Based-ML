# ADR-023 — The week-6 gate failed: clause 3 is unmet, reuse the core

**Status:** Accepted · 2026-12-10 · **Clause 3 superseded by ADR-028 (2026-12-17): met on a pre-screened sample; the gate passes.** · Resolves the gate named in `02 transition MVP plan.md`'s
Summary and ADR-013's "Revisit when," superseding neither — both already named exactly this
outcome as a live possibility, not a hoped-against one.

## The gate, as ADR-021 left it

Continue only if all three hold:

1. edml's median correction error is at least 5x lower than the frontier baseline's best
   observed run. **Measured 16.4x. Passed.**
2. edml's median correction bias is within +/-0.02 while the baseline's share of estimates
   above the true score is >= 0.90 in every run. **Measured +0.0010 vs baseline 1.0000 in all
   three runs. Passed.**
3. At least 3 real notebooks show a verified inflation. **Unmet.**

## What changed since ADR-021

ADR-021 recorded clause 3 as unmet because no real notebook had been audited yet. That is no
longer the reason. Between ADR-021 and this ADR, notebook discovery was widened twice (five
public repositories, 239 notebooks mechanically classified) and ADR-022 fixed a real blocker
(OpenML's cache lookup under `--network=none`). The result is a stronger fact than "untried":

**12 real notebooks have been run through the full audit pipeline. All 12 report
UNVERIFIABLE. None reaches CONFIRMED, SUSPECTED or TRUSTWORTHY.** The reasons, each checked
by hand rather than assumed:

| Notebook | Why it stops at UNVERIFIABLE |
|---|---|
| `handson-ml3-04-training-linear-models` | no estimator was fitted between the split and the claimed metric -- the reconstructor could not find a plan to replay |
| `handson-ml3-05-support-vector-machines`, `pythondatascienceh-5-07-support-vector-machines`, `pythondatascienceh--02-introducing-scikit-learn` | a network call the mechanical classifier's regex did not catch (each notebook fetches something besides what it was screened for) |
| `handson-ml3-06-decision-trees` | missing `graphviz` in the trace image |
| `machine-learning-b-ch03` | missing a repo-local helper module (`python_environment_check`) |
| `pythondatascienceh-05-08-random-forests` | missing a repo-local helper module (`helpers_05_08`) |
| `pythondatascienceh-ameters-and-model-validation` | the claimed score is a search's own `best_score_`; replaying it is out of scope (and, read past the traced cell, it is not a claim the notebook's prose actually makes) |
| `handson-ml3-03-classification`, `--learning-and-random-forests`, `-08-dimensionality-reduction`, `-09-unsupervised-learning` | ADR-022 fixed the OpenML fetch; each still fails on either a second, unrelated network download or resource exhaustion, so none completes (reverted to `needs_network` the same day they were tried) |

Two more candidate repositories had zero notebooks; three more were rejected for lacking a
permissive licence. Widening discovery further has shown real, measured diminishing returns
across three separate attempts this phase, not an untried avenue.

**Fidelity replay has succeeded only on the six golden fixtures, never once on a public
notebook.** That is the honest summary of the real-world half of this benchmark, and it is a
materially stronger basis for this decision than ADR-021 had.

## Decision

**The gate fails.** Clauses 1 and 2 passed; clause 3 did not, and the 12-notebook record above
shows it was given a real chance to, not left untested. Per ADR-013's own stated consequence:
*"If the benchmark does not beat a frontier model alone on confirmed precision and correction
error, that is the finding, and the gate says to move the core to the next idea."* Clauses 1–2
being beaten does not override clause 3 — the gate was written as a conjunction (ADR-021: "all
three hold") precisely so that no single strong result could carry the other two.

Accordingly:

1. **Stop building new audit-MVP-specific scope.** No more interventions, checks, notebook
   discovery, or benchmark work under `02 transition MVP plan.md`'s remaining weeks. Week 6's
   checklist item "Decide at the gate" is closed by this ADR.
2. **The reusable core is kept, not discarded**: the sandbox (`sandbox/`, ADR-005), the
   deterministic intervention engine (`ml/`, `src/app/audit/analysis/`), the evidence graph
   (`domain/evidence.py`), the significance testing (`domain/significance.py`), and the verdict
   policy (`domain/skeptic.py`, `domain/decision.py`) are all measured, tested, and correct on
   their own terms — the gate falsified the *product* (an audit CLI over public notebooks),
   not these components.
3. **"The next idea" is explicitly not decided by this ADR.** ADR-013 named reuse as the
   consequence of failure; it did not name a destination, and this document does not invent
   one. That choice is the user's to make, not mine to default into.
4. The platform under `src/app/` (phases 0–15, pre-pivot) is unaffected and continues to work;
   it was never wired to the audit core, per ADR-013's own consequence, so nothing here touches
   it.

## Why not extend the gate again

ADR-021 already drew this line: *"If a future amendment arrives that happens to retire clause
3, or that replaces 'verified inflation' with something weaker, that is the one to refuse — and
it should be refused by someone other than its author."* Writing a fourth version of the gate
now, after it has failed three times running, would be exactly that amendment. The honest
move is to accept the result the gate was built to produce, including the possibility it
produces "stop."

## Consequences

- `02 transition MVP plan.md`'s Summary line and Week 6 checklist are updated to point here.
- `CLAUDE.md` §12's "CURRENT FOCUS" line needs updating in a future session to reflect that the
  audit MVP is no longer the live priority — left for the next session, since changing CLAUDE.md
  itself is a standing-instruction change the user should see land deliberately, not as a side
  effect of a gate ADR.
- No code changes. This ADR is a record of a decision, not an implementation.

## Revisit when

Someone picks a destination for the reusable core, or decides to resume the audit-CLI product
with a materially different approach to clause 3 (for example: a benchmark design that does not
depend on finding real notebooks with a genuine, confirmable inflation — a harder bar than it
looked at ADR-013's time of writing, now that 12 real attempts have shown why).

## Correction 2026-12-10: most of the 12 should never have been admitted

Re-running today's classifier over the 12 downloaded notebooks reclassifies 7 of them
(`realworld/notebooks.json`): only `handson-ml3-04-training-linear-models` and
`pythondatascienceh-ameters-and-model-validation` are self-contained by current checks. The
first classification predated the image-import listing (`realworld/available.json`) and the
network-pattern fixes, and was never re-run; `handson-ml3-03-classification` was additionally
hidden by an import-checker bug (one unparseable line returned no imports), fixed the same day.
The reasons the current classifier gives -- `graphviz`, `helpers_05_08`,
`python_environment_check`, `sns.load_dataset`, `fetch_lfw_people`, `fetch_california_housing`
-- are the same failures the table above records at run time. **The decision stands, on a
stronger footing:** the run-time failures were predictable before running, so they say even
less about the tool than they appeared to, and the real sample of auditable GitHub tutorial
notebooks was 2, not 12.

## Note (2026-12-10): clauses 1 and 2 re-measured after the ADR-018 amendment

An unconfirmed dropped column is no longer applied to the corrected score, so edml's median
correction error rose from 0.0085 to 0.0174. Clause 1 is now 8.0x (bar 5x), down from 16.4x.
Clause 2's bias is now +0.0072 (bar +/-0.02), up from +0.0010. Both still pass. This decision is
unchanged.
