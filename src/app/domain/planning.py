"""The planner port.

`application/plans.py` needs *a* planner. It must not need `agents.planner`
specifically — that module calls an LLM, logs through infrastructure, and is
exactly the volatile, outward-facing kind of dependency the layering rule
exists to keep out of the application layer.

This was caught by import-linter rather than by review: the application
imported the concrete `Planner`, which imports `infrastructure.logging`, and
the "application talks to infrastructure only through domain ports" contract
failed on the indirect edge. The rule did its job — the violation was two hops
away and invisible in the import list of the file that caused it.

So the application depends on this Protocol, `agents.Planner` satisfies it
structurally (no inheritance, no registration), and a test double is any
object with a `generate` method. The same shape as every other port here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from app.domain.plan_spec import PlanSpec
from app.domain.plan_validation import LeakageSummary, PlanIssue, PlanValidationResult


@dataclass(frozen=True)
class LLMUsageSummary:
    """What a planning run cost, in tokens.

    Kept here rather than reusing `domain.llm.LLMUsage` so the port does not
    force every planner implementation to be LLM-backed. A future
    deterministic or template-based planner would report zeros and satisfy the
    same interface.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class PlannerOutcome:
    """A validated plan set, plus how it was arrived at."""

    plans: tuple[PlanSpec, ...]
    validations: tuple[PlanValidationResult, ...]
    usage: LLMUsageSummary = field(default_factory=LLMUsageSummary)
    # How many model calls it took. Stored because "the planner needed its
    # retry" is a quality signal about the prompt worth watching over time.
    attempts: int = 1
    # One sentence of the model's prose per plan, positionally parallel to
    # `plans`, and **deliberately not a field on `PlanSpec`**. The spec is the
    # declarative contract that reaches the sandbox (ADR-003); prose has no
    # business travelling into an executor. Keeping the two apart here is what
    # lets week 10 store the sentence as a `claim` while the spec stays
    # machine-only.
    #
    # Empty when the model offered no rationale, which is allowed: a plan
    # without a stated reason is a plan that simply makes no claim, and
    # inventing one on the model's behalf would be this system asserting
    # something and then supplying its own evidence for it.
    rationales: tuple[str, ...] = ()

    def rationale_for(self, index: int) -> str:
        """The prose attached to plan `index`, or empty if there is none."""
        return self.rationales[index] if index < len(self.rationales) else ""

    @property
    def is_valid(self) -> bool:
        return bool(self.plans) and all(result.is_valid for result in self.validations)


class PlannerRejectedError(Exception):
    """No valid plan set was produced within the attempt budget.

    Carries the issues rather than just a message, so the caller can persist
    them and a human can see *why* planning failed. "The planner failed" is
    not an answer anyone can act on.
    """

    def __init__(self, message: str, issues: tuple[PlanIssue, ...] = ()) -> None:
        super().__init__(message)
        self.issues = issues


class PlannerPort(Protocol):
    def generate(
        self,
        *,
        problem: Any,
        profile: dict[str, Any],
        leakage: LeakageSummary | None = None,
    ) -> PlannerOutcome: ...

    def generate_revision(
        self,
        *,
        problem: Any,
        profile: dict[str, Any],
        previous_plan: PlanSpec,
        findings: list[dict[str, Any]],
        leakage: LeakageSummary | None = None,
        human_initiated: bool = False,
    ) -> PlannerOutcome: ...
