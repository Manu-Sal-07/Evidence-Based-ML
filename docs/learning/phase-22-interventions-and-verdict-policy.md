# Phase 22 — Interventions measured as paired repeats; the verdict as a pure policy

Audit MVP, Week 3. Files: `src/app/audit/analysis/interventions.py` (worker, unpickles),
`src/app/audit/judge/verdict.py` (parent, pure), `src/app/domain/significance.py`,
`tests/unit/test_verdict_policy.py`, `docs/decisions/018-measured-interventions-and-verdict-policy.md`.

Numbers used below all come from those files and the Week 3 entry in `PROGRESS.md`:
10 repeats by default, a 0.01 minimum drop, a 95% paired-t interval, corrected-score error between
0.0004 and 0.0142 against a 0.02 tolerance.

---

## Q1. Why re-run the user's own protocol at each repeat instead of subtracting one fixed-protocol score from the claimed number? What does pairing by repeat index buy?

**Concept.** A claimed score is one draw from a distribution: one split, one model seed. A fixed-protocol
score is another draw. Their difference mixes the *effect of the fix* with *the luck of two different
draws*. To isolate the effect, both sides must be measured the same way, on the same draws, several times.

**Where it appears.**
- `interventions.py`: `run_repeat(setup, Variant(), r)` is the user's protocol re-run at repeat `r`;
  `run_repeat(setup, variant, r)` is the fixed protocol at the same `r`. A repeat shifts every integer
  `random_state` by `r` (`_fresh`, `_shift`, and the splitter in `_folds`); repeat 0 is the user's own seeds.
- `verdict.py::classify`: `deltas = [u - f for u, f in zip(user_scores, fixed_scores, strict=True)]`, then
  `paired_interval(deltas)`.
- ADR-018, option 2 (subtract once) is the rejected alternative: "a single seed-lucky claim becomes a
  'finding', and there is no interval."

**Interview answer.** "A single subtraction can't tell a real leak from seed luck, and gives no uncertainty.
So I re-run the user's pipeline and the fixed pipeline at the same N seeds and look at the per-seed
differences. Pairing cancels the part of the variation both protocols share, such as which rows landed in
which fold, so the interval on the mean difference is much tighter than comparing two unpaired means, and a
real drop shows up as an interval that excludes zero."

**Common mistakes.**
- Comparing the fixed score to the *claimed* number directly. The claimed number may itself be a lucky seed;
  here the user's side is re-measured, and the claimed score is kept only for the report.
- Using different seeds on the two sides, which makes the delta carry seed noise the fix did not cause.
- Treating more repeats of one dataset as evidence the result generalises. The interval bounds seed noise on
  *this* data; ADR-018 states that limit.

**Related questions.**
- Why is a paired t-test the right test here, and what changes if the two sides are unpaired?
- `fit_before_split` has a corrected-score error of 0.0142 against a 0.02 tolerance. What would you change to
  tighten it, and what would it cost? (More repeats, at about two protocol runs per repeat per hypothesis.)

---

## Q2. For the time-split fix the repeats vary only the model seed. Why does CONFIRMED then require the whole interval to clear 0.01, not just exclude zero?

**Concept.** A confidence interval is only as informative as the variation that went into it. With a
random split, repeats vary the *data sample* as well as the model. With a time-ordered split the folds
are fixed, so repeats vary only the model's seed, and the interval can be extremely narrow while saying
nothing about how a different sample of data would behave. A narrow interval that merely excludes zero would
then look more certain than it is.

**Where it appears.**
- `interventions.py::_varies` returns `"model_seed_only"` when the fixed protocol is a time split (and when
  the user's cv is un-shuffled with no group fix).
- `verdict.py::classify`:
  `excludes_zero and big_enough and (varies != "model_seed_only" or whole_interval_clears)`, where
  `whole_interval_clears = interval.low >= MIN_CONFIRMED_DROP`.
- `tests/unit/test_verdict_policy.py::test_a_model_seed_only_interval_must_clear_the_bar_entirely`: the same
  scores are CONFIRMED when repeats vary split and model seed, and only SUSPECTED when they vary the model
  seed alone (mean drop at least 0.01 but `ci_low` below 0.01).
- On `time_leak` the drop is large enough that this stricter rule is not binding: `PROGRESS.md` and the
  run output show the interval [0.288, 0.301] for a mean drop of 0.295.

**Interview answer.** "The interval only reflects what varied between repeats. With a time split the folds
are fixed, so the interval captures model-seed noise and nothing about data sampling. So I don't let an
interval that just excludes zero confirm a finding there; I require the entire interval to sit above the
0.01 bar. It's a conservative rule for the case where the statistic understates uncertainty. It cost nothing
on the planted bug, whose drop is far above the bar."

**Common mistakes.**
- Reading "interval excludes zero" as "effect is real and general". It means "effect is not zero *given the
  noise that was sampled*".
- Believing the stricter rule was tuned to make a fixture pass. It is not binding on `time_leak`; its purpose
  is the borderline case with a small drop.
- Forgetting that the 0.01 minimum is separate from significance: a drop can be statistically real and still
  under the bar, which the policy labels CLEARED (see the "real but tiny drop" test).

**Related questions.**
- What is `model_seed_only` for a user cv with `shuffle=False`? (Same reason; see `_varies`.)
- Is the rule a threshold on *effect size* or on *uncertainty*? (Both: `mean >= 0.01` and, here, `low >= 0.01`.)

---

## Q3. The worker returns per-repeat scores and the CONFIRMED/CLEARED decision lives in the parent. Why that split, and what attack or failure does it close?

**Concept.** Put the decision where the trust is. The worker process unpickles estimators and arrays produced
by code the user may not have written (ADR-015, Rule 1), so anything it says is untrusted. A verdict should
be a function of *numbers* computed by code we control, in a process that never touches those objects.

**Where it appears.**
- `models.py`: the worker's output is `Measurement(user_scores, fixed_scores, status, reason, varies)`, strict
  and size-capped; there is no status field a worker could set to "CONFIRMED".
- `runner.py::read_intervene_result` validates the schema and checks the number of measurements; any failure
  becomes `unverifiable`, never an exception that aborts the audit and never a guess.
- `judge/verdict.py` imports no pickle and is listed in the pyproject contract "parent-side audit modules
  never import pickle" (Week 3 added `app.audit.judge` and `app.audit.api` to it).
- ADR-018, option 3 (let the worker or an LLM return the status) is rejected: "puts the verdict inside the
  process that unpickles untrusted objects, and makes it untestable as a table."

**Interview answer.** "The worker is the process exposed to untrusted objects, so I keep it dumb: it
returns raw per-repeat scores. The parent applies a fixed rule to them. That closes two things: a malicious
or buggy capture can't assert its own verdict, because there's no verdict field to forge, only numbers that
the parent bounds and checks; and the policy is a pure function, so I can unit-test it as a table of
inputs and expected statuses. The same separation means an LLM explaining findings later has no path to
change one."

**Common mistakes.**
- Thinking validation of the JSON makes the *numbers* trustworthy. It makes them well-formed. A compromised
  worker could still return fake scores; that is why the worker is itself sandboxed (container with
  `--network=none`, read-only rootfs, no capabilities) when running code you did not write.
- Putting thresholds in the worker "because it already has the data". Then changing a threshold means
  changing the code that runs inside the sandbox image.

**Related questions.**
- If the worker returned fabricated scores, what stops a false CONFIRMED? (Nothing in the policy: the defence
  is the sandbox plus the fidelity replay, and the Week 5 benchmark measures precision.)
- Why is `UNVERIFIABLE` a status rather than an exception?

---

## Q4 (Phase 11). The Skeptic's verdict is a pure function of Finding objects. What does that make testable, and what can the LLM still do?

**Concept.** Same principle as Q3, earlier in the project: an LLM proposes and explains, deterministic code
decides (CLAUDE.md §3, §6: "The Skeptic's verdict is computed by a deterministic policy from `Finding`
objects. The LLM writes prose only").

**Where it appears.**
- `domain/skeptic.py`: `decide_verdict` is a pure function of `SkepticFinding` objects and nothing else
  (Phase 11 in CLAUDE.md §12).
- `domain/decision.py`: `recommendation` and `confidence` are computed from the verdict, never asked of the
  model.
- Phase 11 also validates every LLM-proposed evidence citation against the investigation's real evidence
  (`test_hallucinated_evidence_id_rejected`, named in `threat-model.md`).
- The audit's `judge/verdict.py` reuses the idea for a different input type.

**Interview answer.** "Because the verdict depends only on the findings, I can test it exhaustively with
hand-built findings: every combination of severities and statuses has an expected verdict, and I can assert
no hidden input changes it. It also means a hostile document or a jailbroken model can't move it. The LLM
still does useful work: it proposes claims and writes the explanation, but it can't change the verdict, and
anything it cites is checked against real evidence before it is trusted."

**Common mistakes.**
- Letting the model choose between "approve" and "reject" and then "validating" it. Validation after the
  fact still gives the model the decision.
- Testing the prose. Assert on the structured output and the state transition, not on whether the text sounds
  intelligent (CLAUDE.md §8).

**Related questions.**
- What does it mean that "claims, checks and citations never share an author"?
- Which part of the Phase 11 graph loop is the only place `revisions < 2` is checked?

---

## Q5 (Phase 9). Name three flags on the sandbox container and the specific thing each prevents.

**Concept.** Defence in depth for running code you did not write: each flag closes one specific escalation
step, so a failure of one control does not hand over the rest.

**Where it appears.** `src/app/sandbox/launcher.py` (the run configuration), and the same posture is used by
the audit's trace and analysis containers (`docker_runner.py`, `analysis/runner.py`). Any three of:

| Flag | What it prevents |
| --- | --- |
| `network_mode="none"` (and `network_disabled`) | Exfiltrating data or reaching internal services. It removes the network namespace rather than leaving it unconfigured. |
| `read_only=True` | Writing or modifying anything on the container's filesystem, including planting a payload. |
| `user="65534:65534"` | Running as root inside the container. Uid 0 in a container is uid 0 to the kernel for anything that escapes a namespace. |
| `cap_drop=["ALL"]` | Using Linux capabilities (raw sockets, mounting, changing ownership) that a non-isolated process would hold. |
| `security_opt=["no-new-privileges"]` | A setuid binary or file capability granting privileges, "the usual next step after a foothold". |
| `tmpfs={"/tmp": "rw,noexec,nosuid,size=…"}` | Unbounded scratch writes, and executing a payload staged in `/tmp`, because of `noexec`/`nosuid` and the size cap. |
| memory / cpu / pids limits | A memory bomb, CPU hog or fork bomb taking down the host. |

**Interview answer.** "I run one container per run with no network, a read-only root filesystem, a non-root
uid, all capabilities dropped and no-new-privileges. No network stops exfiltration; read-only stops
persistence; non-root plus dropped capabilities and no-new-privileges mean that even if the code gets a
foothold, it can't escalate. I add memory, CPU and pids limits so a hostile or just buggy job can't starve
the host. Honest caveat: the Docker socket the launcher uses is root-equivalent, which `threat-model.md`
§95 records with a closing condition."

**Common mistakes.**
- Calling `--network=none` "sandboxing" on its own. It stops one thing.
- Forgetting the resource limits: a container with perfect isolation can still exhaust host memory.
- Assuming local mode is isolated. The local trace and analysis runners are plain subprocesses for your own
  code (ADR-015); only `--docker` is the sandbox.

**Related questions.**
- Why is the input mounted read-only and the output the only writable mount?
- Why can't the launcher's Docker socket access be treated as safe? (`threat-model.md` §95.)
