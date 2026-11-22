# Phase 11 — The Skeptic, the Decision engine, and the revision loop

Revision notes from the week-11 build session (2026-09-19), graded live against five
unseen questions. Format per `CLAUDE.md` §11: Concept → Where it appears → Interview
answer → Common mistakes → Related questions.

**Scorecard: 3 correct outright, 2 correct on the mechanism with a precision gap** —
one on *when* a database constraint actually fires, one on *what* would actually
happen in a counterfactual that was reasoned through speculatively rather than traced
in the code.

---

## 1. Join table vs. array column for a citation relationship

**Concept.** The same "does this relationship need to be its own table?" question week
10 answered for `claim_evidence`, answered the opposite way this week for
`decisions.cited_evidence`. Knowing *why* they differ, not just that they do, is what
separates a rule from a reflex.

**Where it appears.** Migration `c1e7a90b3d64` (`claim_evidence`, a composite primary
key on `(claim_id, evidence_id, relation)`) versus migration `e2f9c4a7b1d3`
(`decisions.cited_evidence UUID[]`).

**Interview answer.** "A join table earns its cost when the edge carries its own
attribute that something needs to query *from the other side* — `claim_evidence.relation`
is queried both 'what supports this claim' and 'what does this evidence bear on', and
concurrent writers can add edges independently. `cited_evidence` is a flat list with no
attribute of its own, written once, by one writer, in one transaction, and nothing ever
asks 'which decisions cited evidence X' at a frequency that would justify an index. A
plain array is the honest, cheaper shape for that."

**Sri's answer: correct**, with the same three reasons (edge attributes, reverse
queryability, single-writer vs. concurrent-writer) the migration's own docstring gives.

**Common mistakes.** Defaulting to "always normalize" or "always denormalize" instead
of asking what the specific relationship needs. `claim_evidence` and `cited_evidence`
are structurally the same shape (an evidence id cited by something) and still deserve
opposite designs.

**Related questions.** If `decisions` ever needed to distinguish *why* each piece of
evidence was cited (supports vs. contextualizes), would the array still be the right
call? (No — the moment an edge needs its own attribute, it needs its own table, which
is exactly the `claim_evidence` case.)

---

## 2. A CHECK constraint stops the *data*, not necessarily the *failure mode*

**Concept.** "The database won't let a bad state exist" and "the system fails
gracefully when it's asked to create one" are two different guarantees. This project
leans hard on the first (CLAUDE.md §6: "prefer database constraints... whenever a bad
state can be made unrepresentable") — but the second still has to be checked
separately, per call site.

**Where it appears.** `investigations_revision_count_check` (`revision_count >= 0 AND
revision_count <= 2`, migration `c92d5a1f4e77`) and
`SqlAlchemyInvestigationRepository.increment_revision_count`
(`infrastructure/db/repositories.py:521`), called from
`PlanService.propose_revision_for_graph`, called from the `revise_plan` node.

**Interview answer.** "Postgres checks a `CHECK` constraint per-statement, not
deferred to `COMMIT` — so if the routing function's own budget check were ever wrong
and `revise_plan` ran a third time, the `UPDATE ... RETURNING` inside
`increment_revision_count` would raise `IntegrityError` at the moment it executes, not
at the end of the transaction. That guarantees the bad state — revision_count reaching
3 — never exists. What it does *not* guarantee is a clean failure: `revise_plan`'s
except clause only catches `PlannerRejectedError`, `LLMUnavailableError`, `LLMError`
and `InvalidInputError` — an `IntegrityError` isn't any of those, so it propagates out
of the node as an unhandled exception rather than a recorded `NodeError`, and the two
writes earlier in the same call — superseding the old plan version, inserting the
new one — never get committed either, since nothing in that session ever reaches
`uow.commit()`."

**Sri's answer: the mechanism was right, the timing was off.** He placed the
constraint check at commit time ("PostgreSQL evaluates... the transaction rolls
back"). It actually fires at the `execute()` call inside `increment_revision_count`,
before `propose_revision_for_graph`'s own commit is ever reached. The distinction
matters because of what it implies for the *rest* of that transaction: two writes
(`supersede_approved`, `add_version`) already ran in the same uncommitted session, and
whether they survive depends on exactly where and how the failure is caught — which,
traced through, it currently isn't, cleanly. This is the harder, more realistic
version of the question: the invariant holds, but the failure a caller would actually
see is an ugly crash, not a graceful rejection.

**Common mistakes.**
- Assuming a constraint failing is always "the transaction rolls back cleanly and the
  caller gets a nice error." What the caller gets depends entirely on whether anything
  in the call stack actually catches the specific exception type the constraint
  produces.
- Confusing "when Postgres checks a constraint" (per-statement, unless explicitly
  deferred) with "when the whole transaction's effects become visible" (`COMMIT`).
  They are not the same moment.

**Related questions.** What would it take to make this fail gracefully instead of
crashing the node? (Catch `IntegrityError` — or more precisely the driver's wrapped
constraint-violation type — in `revise_plan` alongside the other four exception
types, and translate it into a `_fail(..., retryable=False)`, since a revision-budget
violation is a logic bug, not something retrying would fix.)

---

## 3. Cardinality: one report per execution, one decision per investigation

**Concept.** A revision produces a new execution, which gets trained and judged
independently — so "how many times was this judged" and "what is the final answer"
are genuinely different questions with different natural cardinalities.

**Where it appears.** `skeptic_reports.execution_id UNIQUE` vs.
`decisions.investigation_id UNIQUE` (migration `e2f9c4a7b1d3`); the loop itself in
`agents/graph.py::_route_after_skeptic`.

**Interview answer.** "Each execution — the original plan, plus up to two revisions —
gets trained and judged on its own, so up to three `skeptic_reports` rows can exist
for one investigation, one per attempt. But there is exactly one final answer
regardless of how many attempts it took, so `decisions` is keyed to the investigation,
not the execution, and the unique constraint makes 'there can only be one' a fact the
database enforces rather than a convention the code has to remember."

**Sri's answer: correct**, including the up-to-three-executions arithmetic from
`MAX_REVISIONS = 2`.

**Common mistakes.** Assuming every "judgement" table should be scoped the same way.
The natural scope is whatever the judgement is actually *about* — an execution's
result, or an investigation's final outcome — and those are not always the same
entity.

---

## 4. `extra="forbid"` on graph state — caught immediately, not eventually

**Concept.** Enforcing an invariant "at the boundary" only means something if you can
say exactly which boundary and what actually happens there — not just that
"validation would catch it eventually."

**Where it appears.** `agents/state.py::InvestigationState`,
`model_config = ConfigDict(extra="forbid")`; `tests/unit/test_graph_state.py::
test_an_unknown_field_is_rejected`.

**Interview answer.** "LangGraph reconstructs the state object from the merged delta
after every node returns, which means it re-runs Pydantic validation on the whole
schema at that point. `extra='forbid'` makes an unexpected key — a raw `Session`
smuggled in by mistake — an immediate `ValidationError`, before the checkpointer ever
touches it. Without that guard, the failure would still happen, just one layer later
and less legibly: the checkpointer serializes state to JSON or msgpack to write it to
Postgres, and a live `Session` object isn't serializable, so it would fail there
instead — a `TypeError` from the serializer, not a validation error naming the field
that caused it."

**Sri's answer: correct on the mechanism**, right down to naming the validation step
as the actual catch point. The speculative tail — "socket corruption," "catastrophic
memory leaks" from resuming a checkpoint with a dead session days later — overreached.
That scenario can't actually occur, because `extra="forbid"` (and, if it somehow
didn't, the serializer) stops it well before a checkpoint could ever be written with a
`Session` inside it. The real, traceable failure one layer down is a plain
serialization `TypeError` — this session's own test output had a live example of the
same class of warning (`"Deserializing unregistered type app.agents.state.NodeError
from checkpoint"`), which is the mundane, actual shape this kind of failure takes.

**Common mistakes.** Reasoning about what "would" happen from first principles instead
of tracing the actual code path. It is easy to imagine a dramatic failure a few layers
downstream; the useful interview answer names the *specific* mechanism at the
*specific* layer, which is usually far less dramatic than the story your intuition
supplies.

**Related questions.** Why is state validated on every super-step rather than only
once, at the start of the run? (Because a node's return value is new, untrusted input
every time — the schema exists to gate what any node can smuggle into the checkpoint,
not just what the caller originally provided.)

---

## 5. (Week 9, spaced repetition) OOM attribution: who acts, who discovers

**Concept.** A resource kill and the *classification* of that kill are two separate
steps performed by two separate things — the kernel enforces the limit, our own code
figures out afterward what happened.

**Where it appears.** `sandbox/launcher.py::_wait` — `container.reload()` then
`container.attrs["State"]["OOMKilled"]` — distinguishing `exit_reason="oom_killed"`
from `exit_reason="timeout"`, both of which exit `137`. `application/execution.py::
_run_one`'s failure branch: one `ExperimentRun` row, `fold_index=None`,
`status="FAILED"`, `resource_usage` carrying `exit_reason`/`exit_code`/
`duration_seconds`; zero `metrics` rows, because the per-fold loop that would write
them never runs.

**Interview answer.** "The Linux kernel's cgroup memory controller is what actually
*acts* — it sends `SIGKILL` to the process inside the container the moment the memory
limit is exceeded, and the container exits with code 137. Our sandbox launcher, back
in the worker process, doesn't see that happen directly; it *discovers* it afterward
by reloading the container's attributes and checking `State.OOMKilled`, which is the
only way to tell an OOM kill apart from a timeout kill — both produce the same exit
code. Whichever it was, the executor writes one `experiment_runs` row with
`fold_index` NULL and `status='FAILED'`, because the container died before any fold
metrics existed to record — and zero rows land in `metrics` for that experiment."

**Sri's answer: correct throughout**, matching the code precisely, including the
`resource_usage` shape and the zero-metrics consequence. One phrasing note: he wrote
"which process notices first" for the kernel — the kernel's cgroup controller *acts*
(it is the one sending the signal); the launcher is what *notices*, after the fact,
by inspecting container state. Worth keeping the two verbs distinct in a real answer,
since an interviewer's likely follow-up is "so who decides this was an OOM kill and
not something else" — and the answer is specifically our own polling code, not the
kernel volunteering the information.

**Common mistakes.** Assuming exit code 137 alone is enough to attribute a kill. It
is the same code for `SIGKILL` regardless of who sent it or why — a hard timeout and
an OOM kill are indistinguishable by exit code alone, which is exactly why
`OOMKilled` has to be read from container state rather than inferred from the number.

**Related questions.** What would change if the container also had a `--pids-limit`
and a fork bomb tripped it instead of memory? (Same `SIGKILL`/137 shape, but
`OOMKilled` would be `False` — the process table limit isn't the memory cgroup, so
this exact discriminator would report it as a plain nonzero exit rather than
attributing it correctly; a real gap worth knowing about rather than assuming the
current two-way split is exhaustive.)
