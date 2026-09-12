"""The declarative experiment specification.

ADR-003, the project's most consequential decision: **an LLM never writes
code.** It emits one of these — a JSON document describing an experiment — and
a fixed executor interprets it. Everything good about the rest of the system
follows from that choice:

- Plans are diffable, so human approval is review rather than theatre.
  "Validation changed from KFold to TimeSeriesSplit" is a two-line diff.
- Plans are data, so every stage is unit-testable. Generated code can only be
  executed and hoped about.
- Same spec + same dataset version + same seed = same numbers, which is the
  provenance claim the product rests on.
- Arbitrary code execution stops being the primary threat.

**This schema is the security boundary.** Pydantic rejects anything outside
it before a single value reaches the executor, so the set of things any
caller — LLM or human — can express is exactly what is written here. Every
enum is sourced from `ml/model_registry.py` rather than restated, because two
lists that must agree eventually will not.

Note what the schema deliberately cannot express: a file path, a module name,
a callable, a code fragment, or a raw SQL string. There is nowhere to put one.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.model_registry import (
    METRIC_KEYS,
    MODEL_KEYS,
    PREPROCESSING_KINDS,
    VALIDATION_STRATEGIES,
    resolve,
    resolve_metric,
)

# Bumped when a schema change alters which documents are accepted. Stored on
# the plan version so a spec written months ago can still be read back with
# the rules that were in force when it was approved.
PLAN_SPEC_VERSION = "1.0.0"

TaskType = Literal["binary_classification", "multiclass_classification", "regression"]

# Column names come from a CSV, which is untrusted input (threat-model §90/§99).
# They are stored, logged, and in week 6 embedded in prompts as delimited data,
# so an unbounded one is both a storage and a prompt-budget problem.
ColumnName = Annotated[str, Field(min_length=1, max_length=512)]


class _Strict(BaseModel):
    """Base for every node in the spec.

    `extra="forbid"` is the load-bearing setting. Without it, an LLM emitting
    a plausible-but-invented field — `"eval_code": "..."`, `"custom_model":
    "pkg.mod:Cls"` — would have it silently dropped, and the plan a human
    approved would differ from the plan the model proposed. Forbidding extras
    turns that into a validation failure the reprompt path can show the model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class PreprocessingStep(_Strict):
    """One transformation, applied in list order.

    Order is explicit and preserved rather than inferred, because
    preprocessing order changes results — scaling before imputation is not the
    same experiment as imputing before scaling — and a reviewer approving a
    plan has to be able to see the sequence they are approving.
    """

    kind: Literal[PREPROCESSING_KINDS]  # type: ignore[valid-type]
    columns: list[ColumnName] = Field(default_factory=list, max_length=4096)
    # Step-specific options, validated per kind below rather than by a union
    # of five near-identical models — which would triple the schema for a
    # handful of keys.
    options: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_options_for_kind(self) -> PreprocessingStep:
        allowed: dict[str, set[str]] = {
            "drop_columns": set(),
            "impute_numeric": {"strategy", "fill_value"},
            "impute_categorical": {"strategy", "fill_value"},
            "one_hot_encode": {"handle_unknown", "max_categories"},
            "standard_scale": set(),
        }
        unknown = set(self.options) - allowed[self.kind]
        if unknown:
            raise ValueError(f"unknown options for {self.kind}: {sorted(unknown)}")

        strategy = self.options.get("strategy")
        numeric_strategies = {"mean", "median", "constant"}
        categorical_strategies = {"most_frequent", "constant"}
        if self.kind == "impute_numeric" and strategy not in {None, *numeric_strategies}:
            raise ValueError("impute_numeric strategy must be mean, median or constant")
        if self.kind == "impute_categorical" and strategy not in {None, *categorical_strategies}:
            raise ValueError("impute_categorical strategy must be most_frequent or constant")

        # A step that names no columns is almost always a mistake rather than
        # "apply to everything" — and guessing which one it meant is exactly
        # the kind of silent repair ADR-010 forbids.
        if self.kind == "drop_columns" and not self.columns:
            raise ValueError("drop_columns requires at least one column")
        return self


class ModelChoice(_Strict):
    """Which model, and how it is configured.

    `model_key` is a string from a closed list, resolved through
    `model_registry.resolve`. It is never a dotted path and never reaches
    `importlib` — that is ADR-003's central consequence, and the reason this
    field is a `Literal` rather than a `str`.
    """

    model_key: Literal[MODEL_KEYS]  # type: ignore[valid-type]
    hyperparameters: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_hyperparameters(self) -> ModelChoice:
        spec = resolve(str(self.model_key))
        known = {h.name: h for h in spec.hyperparameters}

        unknown = set(self.hyperparameters) - set(known)
        if unknown:
            raise ValueError(f"unknown hyperparameters for {self.model_key}: {sorted(unknown)}")

        for name, value in self.hyperparameters.items():
            knob = known[name]
            if knob.choices is not None and str(value) not in knob.choices:
                raise ValueError(f"{name} must be one of {list(knob.choices)}")
            # Bounds are a resource control as much as a correctness one:
            # `n_estimators: 100000` is valid JSON and a denial of service.
            numeric = isinstance(value, int | float) and not isinstance(value, bool)
            if numeric and knob.minimum is not None and float(value) < knob.minimum:
                raise ValueError(f"{name} must be >= {knob.minimum}")
            if numeric and knob.maximum is not None and float(value) > knob.maximum:
                raise ValueError(f"{name} must be <= {knob.maximum}")
        return self


class ValidationStrategy(_Strict):
    """How the data is split.

    The field that matters most in the whole document. Getting this wrong is
    how a result becomes optimistic and unfalsifiable at the same time —
    random K-Fold on temporal data trains on the future and scores itself on
    the past, and the number it produces looks excellent.
    """

    strategy: Literal[VALIDATION_STRATEGIES]  # type: ignore[valid-type]
    # Bounded on both sides: 1 fold is not cross-validation, and 50 folds on a
    # large dataset is a resource decision disguised as a statistical one.
    n_splits: int = Field(default=5, ge=2, le=20)
    shuffle: bool = True
    # Present so the whole experiment is reproducible from the document alone,
    # which is what makes "same spec + same bytes = same numbers" true.
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _time_series_never_shuffles(self) -> ValidationStrategy:
        if self.strategy == "time_series_split" and self.shuffle:
            # Shuffling a time-series split destroys the only property it has.
            raise ValueError("time_series_split cannot shuffle")
        return self


class PlanSpec(_Strict):
    """A complete, executable experiment description.

    Deliberately self-contained: everything the executor needs is in this
    document, so a plan can be re-run months later from the row alone without
    reconstructing the context that produced it.
    """

    spec_version: str = PLAN_SPEC_VERSION
    task_type: TaskType
    target: ColumnName
    feature_columns: list[ColumnName] = Field(min_length=1, max_length=4096)
    preprocessing: list[PreprocessingStep] = Field(default_factory=list, max_length=64)
    model: ModelChoice
    validation: ValidationStrategy
    metrics: list[Literal[METRIC_KEYS]] = Field(min_length=1, max_length=16)  # type: ignore[valid-type]
    primary_metric: Literal[METRIC_KEYS]  # type: ignore[valid-type]
    # Marks the honest floor a candidate has to beat (CONTEXT.md §28). The
    # planner must propose one; `plan_validation` enforces it across a set.
    is_baseline: bool = False

    @field_validator("feature_columns")
    @classmethod
    def _features_are_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("feature_columns contains duplicates")
        return value

    @model_validator(mode="after")
    def _internally_consistent(self) -> PlanSpec:
        """Checks answerable from the document alone.

        Anything needing the dataset — does this column exist, is the target
        imbalanced, does a feature carry a leakage finding — belongs to
        `ml/plan_validation.py`, which has the profile and the findings. The
        split is deliberate: this half runs anywhere, including inside a
        Pydantic parse of untrusted JSON.
        """
        if self.target in self.feature_columns:
            # The single most damaging plan-level mistake, and trivially
            # checkable: a model trained on its own target scores perfectly
            # and means nothing.
            raise ValueError("target must not appear in feature_columns")

        if self.primary_metric not in self.metrics:
            raise ValueError("primary_metric must be one of the reported metrics")

        model_spec = resolve(str(self.model.model_key))
        if self.task_type not in model_spec.supported_tasks:
            raise ValueError(f"{self.model.model_key} does not support {self.task_type}")

        for metric in self.metrics:
            metric_spec = resolve_metric(str(metric))
            if self.task_type not in metric_spec.supported_tasks:
                raise ValueError(f"metric {metric} does not apply to {self.task_type}")

        if self.is_baseline != model_spec.is_baseline:
            # Keeps the flag honest. A plan claiming to be the baseline while
            # running gradient boosting would let a strong model masquerade as
            # the floor it is supposed to be beaten against.
            raise ValueError(
                "is_baseline must match whether the chosen model is a registry baseline"
            )

        return self

    def summary(self) -> dict[str, Any]:
        """A compact, diff-friendly view for approval UIs and logs."""
        return {
            "task_type": self.task_type,
            "model": self.model.model_key,
            "validation": f"{self.validation.strategy}(n_splits={self.validation.n_splits})",
            "primary_metric": self.primary_metric,
            "features": len(self.feature_columns),
            "preprocessing": [step.kind for step in self.preprocessing],
            "is_baseline": self.is_baseline,
        }
