"""What the user is actually trying to predict.

`hld.md` §4.3 has `understand_problem` as an **LLM** node that turns free text
into this object. That is week 6. This module is the half that must not be an
LLM: the *type*, and the deterministic validation of it against a real dataset
profile.

Building it a week early is deliberate. The node table lists the guard on
`understand_problem` as "Pydantic schema; target must exist in the profile" —
which is a rule about columns and types, not about language. Writing it now
means week 6 adds only the model call, against a contract that already exists
and is already tested. Writing it *with* the LLM would mean designing the
validation under integration pressure, which is how validation ends up
shaped around what the model happens to emit.

The prime directive applied to one object: the LLM proposes a `ProblemSpec`,
this code decides whether it is coherent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from app.domain.errors import InvalidInputError

TaskType = Literal["binary_classification", "multiclass_classification", "regression"]

_TASK_TYPES: frozenset[str] = frozenset(
    {"binary_classification", "multiclass_classification", "regression"}
)


@dataclass(frozen=True)
class ProblemSpec:
    """A validated statement of the modelling problem.

    Frozen, and only constructible through `validated_against_profile` in
    practice, so a spec that exists is a spec that matched a real dataset at
    the moment it was made. `time_column` is the **prediction cutoff**: the
    point in time after which nothing may be known. That single field is what
    makes temporal leakage detectable at all — without it, "information from
    the future" has no definition to test against.
    """

    task_type: TaskType
    target: str
    time_column: str | None = None

    @property
    def is_classification(self) -> bool:
        return self.task_type in {"binary_classification", "multiclass_classification"}


def validate_against_profile(
    *,
    task_type: str,
    target: str,
    time_column: str | None,
    profile: dict[str, Any],
) -> ProblemSpec:
    """Check a proposed spec against the dataset it claims to describe.

    Every rule here is a fact about the data, checkable without a model.
    They are listed in the order that gives the most useful error: an
    unknown task type is a caller bug, a missing column is a typo, and a
    target that cannot support the stated task is a genuine modelling
    mistake — which is the one worth an explicit message.
    """
    if task_type not in _TASK_TYPES:
        raise InvalidInputError(
            "unknown task type",
            details={"task_type": task_type, "allowed": sorted(_TASK_TYPES)},
        )

    columns = {str(column["name"]): column for column in profile.get("columns", [])}
    if target not in columns:
        # Deliberately does not list the available columns. This message can
        # reach an LLM retry prompt in week 6, and echoing the full schema
        # back into a prompt is how a dataset's column names start steering
        # generation.
        raise InvalidInputError("target column is not present in the dataset profile")

    if time_column is not None:
        if time_column not in columns:
            raise InvalidInputError("time column is not present in the dataset profile")
        if time_column == target:
            raise InvalidInputError("time column and target must be different columns")
        if columns[time_column]["semantic_type"] != "datetime":
            raise InvalidInputError(
                "time column is not a date or timestamp column",
                details={"semantic_type": columns[time_column]["semantic_type"]},
            )

    _check_target_supports_task(task_type, columns[target])
    return ProblemSpec(
        task_type=task_type,  # type: ignore[arg-type]  # membership checked above
        target=target,
        time_column=time_column,
    )


def _check_target_supports_task(task_type: str, target_column: dict[str, Any]) -> None:
    """Reject a target that cannot possibly support the stated task.

    This is the check that earns its place. A constant target makes every
    metric meaningless; a two-valued target under `regression` is almost
    always someone meaning classification; and a genuinely continuous column
    under `binary_classification` would silently train a model on a target
    with thousands of classes. Each of these produces a plausible-looking
    run and a worthless result, which is precisely the failure this product
    exists to catch — so catching it before any compute is spent is the
    cheapest possible version of the whole value proposition.
    """
    distinct = int(target_column["distinct_count"])

    if target_column["is_empty"]:
        raise InvalidInputError("target column is entirely missing")
    if distinct <= 1:
        raise InvalidInputError("target column is constant, so no model can learn anything from it")

    if task_type == "binary_classification" and distinct != 2:
        raise InvalidInputError(
            "binary classification needs a target with exactly two distinct values",
            details={"distinct_count": distinct},
        )

    if task_type == "multiclass_classification":
        if distinct < 3:
            raise InvalidInputError(
                "multiclass classification needs a target with three or more classes",
                details={"distinct_count": distinct},
            )
        if target_column["semantic_type"] == "float":
            raise InvalidInputError("a continuous target cannot be a classification target")

    if task_type == "regression" and target_column["semantic_type"] not in {"integer", "float"}:
        raise InvalidInputError(
            "regression needs a numeric target",
            details={"semantic_type": target_column["semantic_type"]},
        )
