"""The verdict policy is the one place a status is decided, so its edges are tested directly.

Every case is a list of per-repeat scores; the policy sees nothing else, which is what makes
"a notebook comment cannot change a verdict" true by construction.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.audit.analysis.models import (
    InterveneRequest,
    InterventionSpec,
    Measurement,
    ReplayResult,
)
from app.audit.judge.verdict import (
    Finding,
    FindingStatus,
    Verdict,
    classify,
    overall_verdict,
    require_confirmation,
)
from app.audit.reconstruct.plan import ReconstructionPlan

SPEC = InterventionSpec(kind="GROUP_SPLIT", columns=["a"])


def _m(user, fixed, varies="split_and_model_seed", status="measured") -> Measurement:
    return Measurement(
        specs=[SPEC], status=status, user_scores=user, fixed_scores=fixed, varies=varies
    )


def test_a_large_consistent_drop_is_confirmed() -> None:
    status, numbers = classify(_m([0.90, 0.91, 0.89, 0.90, 0.92], [0.60, 0.62, 0.59, 0.61, 0.60]))

    assert status is FindingStatus.CONFIRMED
    assert numbers["ci_low"] > 0 and numbers["measured_drop"] > 0.25


def test_a_real_but_tiny_drop_is_cleared_not_confirmed() -> None:
    """Statistically distinguishable from zero, but under the 0.01 bar: not worth a finding."""
    status, numbers = classify(
        _m([0.800, 0.801, 0.799, 0.800, 0.801], [0.795, 0.796, 0.794, 0.795, 0.796])
    )

    assert numbers["ci_low"] > 0
    assert status is FindingStatus.CLEARED


def test_a_noisy_drop_whose_interval_includes_zero_is_only_suspected() -> None:
    status, numbers = classify(_m([0.80, 0.70, 0.90, 0.75, 0.85], [0.70, 0.80, 0.78, 0.82, 0.74]))

    assert numbers["ci_low"] < 0 < numbers["ci_high"]
    assert status is FindingStatus.SUSPECTED


def test_no_difference_at_all_is_cleared() -> None:
    status, _ = classify(_m([0.9, 0.9, 0.9], [0.9, 0.9, 0.9]))

    assert status is FindingStatus.CLEARED


def test_a_model_seed_only_interval_must_clear_the_bar_entirely() -> None:
    """With a fixed split the interval reflects only the model's seed, so it cannot vouch for
    data-sampling noise. A mean of 0.011 whose interval dips under 0.01 is not enough there."""
    user = [0.812, 0.815, 0.810, 0.813, 0.811]
    fixed = [0.800, 0.806, 0.798, 0.804, 0.796]

    assert classify(_m(user, fixed, "split_and_model_seed"))[0] is FindingStatus.CONFIRMED
    status, numbers = classify(_m(user, fixed, "model_seed_only"))
    assert numbers["ci_low"] < 0.01 <= numbers["measured_drop"]
    assert status is FindingStatus.SUSPECTED


def test_an_unmeasured_intervention_is_unverifiable_with_its_reason() -> None:
    measurement = Measurement(specs=[SPEC], status="unverifiable", reason="column not captured")

    status, numbers = classify(measurement)

    assert status is FindingStatus.UNVERIFIABLE and numbers["reason"] == "column not captured"


def test_a_single_repeat_cannot_confirm_anything() -> None:
    assert classify(_m([0.9], [0.5]))[0] is FindingStatus.UNVERIFIABLE


def _finding(status: FindingStatus) -> Finding:
    return Finding(intervention="GROUP_SPLIT", status=status, summary="s")


def _replay(status: str) -> ReplayResult:
    return ReplayResult(status=status, claimed_score=0.9)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("findings", "replay", "claimed", "expected"),
    [
        ([FindingStatus.CONFIRMED], "reproduced", 0.9, Verdict.INFLATED),
        # A confirmed data finding stands even when the structural replay diverged.
        ([FindingStatus.CONFIRMED], "diverged", 0.9, Verdict.INFLATED),
        ([FindingStatus.CLEARED], "reproduced", 0.9, Verdict.TRUSTWORTHY),
        ([FindingStatus.SUSPECTED], "reproduced", 0.9, Verdict.TRUSTWORTHY),
        ([], "reproduced", 0.9, Verdict.TRUSTWORTHY),
        # Not proven wrong, but not reproduced either: never "trustworthy".
        ([], "diverged", 0.9, Verdict.UNVERIFIABLE),
        ([FindingStatus.UNVERIFIABLE], "unverifiable", 0.9, Verdict.UNVERIFIABLE),
        # A hypothesis raised but not tested is not an all-clear, even on an exact replay.
        ([FindingStatus.UNVERIFIABLE], "reproduced", 0.9, Verdict.UNVERIFIABLE),
        (
            [FindingStatus.CLEARED, FindingStatus.UNVERIFIABLE],
            "reproduced",
            0.9,
            Verdict.UNVERIFIABLE,
        ),
        # ...but a confirmed leak is still a confirmed leak.
        (
            [FindingStatus.CONFIRMED, FindingStatus.UNVERIFIABLE],
            "reproduced",
            0.9,
            Verdict.INFLATED,
        ),
        ([], "reproduced", None, Verdict.UNVERIFIABLE),
    ],
)
def test_the_overall_verdict_table(findings, replay, claimed, expected) -> None:
    assert overall_verdict([_finding(s) for s in findings], _replay(replay), claimed) is expected


def test_the_intervention_allow_list_rejects_anything_else() -> None:
    """ADR-003's pattern: a kind the engine does not implement cannot be expressed at all."""
    for kind in ("RUN_ARBITRARY_CODE", "NESTED_CV", "import os", ""):
        with pytest.raises(ValidationError):
            InterventionSpec(kind=kind)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        InterventionSpec.model_validate({"kind": "DROP_COLUMN", "columns": [], "code": "x"})


def test_the_request_is_bounded() -> None:
    plan = ReconstructionPlan(kind="unverifiable")
    too_many = [InterventionSpec(kind="DEDUPLICATE_THEN_SPLIT")] * 17

    with pytest.raises(ValidationError):
        InterveneRequest(plan=plan, specs=too_many)
    with pytest.raises(ValidationError):
        InterveneRequest(plan=plan, specs=[], repeats=10_000)
    with pytest.raises(ValidationError):
        InterventionSpec(kind="DROP_COLUMN", columns=["x" * 201])


DROP = {"measured_drop": 0.08, "reason": "x"}


def test_a_measured_drop_confirms_a_column_only_if_a_person_did() -> None:
    held, detail = require_confirmation(
        "DROP_COLUMN", ["Weight"], FindingStatus.CONFIRMED, DROP, []
    )
    assert held is FindingStatus.SUSPECTED and detail["needs_confirmation"] == ["Weight"]

    kept, _ = require_confirmation(
        "DROP_COLUMN", ["Weight"], FindingStatus.CONFIRMED, DROP, ["Weight"]
    )
    assert kept is FindingStatus.CONFIRMED


@pytest.mark.parametrize("status", [FindingStatus.SUSPECTED, FindingStatus.CLEARED])
def test_the_rule_only_ever_withholds_a_confirmation(status) -> None:
    assert require_confirmation("DROP_COLUMN", ["a"], status, DROP, []) == (status, DROP)


def test_a_structural_fix_needs_no_one_to_confirm_it() -> None:
    # Moving a scaler into the folds is a fact about the code, not about when data was recorded.
    status, _ = require_confirmation("GROUP_SPLIT", ["id"], FindingStatus.CONFIRMED, DROP, [])
    assert status is FindingStatus.CONFIRMED


def test_an_open_question_makes_the_audit_unverifiable_not_trustworthy() -> None:
    open_question = _finding(FindingStatus.SUSPECTED).model_copy(
        update={"detail": {"needs_confirmation": ["Weight"]}}
    )
    assert overall_verdict([open_question], _replay("reproduced"), 0.9) is Verdict.UNVERIFIABLE
