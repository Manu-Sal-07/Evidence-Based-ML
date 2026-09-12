"""The model allow-list.

**This module is the reason ADR-003 holds.** That ADR's most important
consequence is one sentence: `model_key` is an allow-listed string resolved by
a factory, *never* an importable path. A field that reaches `importlib` — or
`eval`, or `getattr` on a module — reopens the arbitrary-code-execution door
the entire declarative-plan decision exists to close, and it reopens it for a
string an LLM wrote.

So the registry is a literal dictionary. Resolving a key that is not in it
raises. There is no fallback, no dynamic import, no "if it looks like a
sklearn path". The set of models this system can run is the set of models
someone deliberately added to this file.

**No estimators are constructed here.** A `ModelSpec` is metadata: which task
types the model supports, which hyperparameters it accepts and within what
bounds, and whether it counts as a baseline. Week 9's executor is what turns a
spec into a fitted model, inside the sandbox. Keeping construction out means
this module — and therefore plan validation — stays importable without
scikit-learn, which is what lets the whole planning path be unit-tested
without a training dependency.

**Why this lives in `domain/` rather than `ml/`.** It contains no ML: no
fitting, no arithmetic, not even an import of numpy. What it holds is the
closed set of identifiers the system is willing to accept, which is a business
rule about what may be expressed — the same kind of thing as a status enum.
Putting it in `ml/` would also have forced `domain/plan_spec.py` to import
upward out of the innermost layer, which is the dependency direction the
whole layering exists to prevent. Week 9's executor imports *from* here and
maps keys to estimators; the allow-list is the contract, the executor is the
implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.domain.errors import InvalidInputError

TaskType = Literal["binary_classification", "multiclass_classification", "regression"]

# Bumped when a change to the registry alters which plans are valid. Recorded
# on a plan version so "why was this plan accepted in March" stays answerable.
REGISTRY_VERSION = "1.0.0"


@dataclass(frozen=True)
class HyperparameterSpec:
    """One tunable knob, with bounds the validator enforces.

    Bounds exist because the values arrive from an LLM. `n_estimators: 100000`
    is schema-valid JSON, and without a ceiling it is a resource-exhaustion
    vector wearing a modelling decision's clothes — the sandbox would kill it
    in week 9, but failing at validation costs nothing and explains itself.
    """

    name: str
    kind: Literal["int", "float", "str", "bool"]
    default: object
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ModelSpec:
    """What the system knows about one allow-listed model."""

    key: str
    display_name: str
    supported_tasks: frozenset[str]
    hyperparameters: tuple[HyperparameterSpec, ...] = ()
    # A baseline is the honest floor a candidate has to beat. CONTEXT.md §28:
    # "every serious experiment should have a baseline". Marking them in the
    # registry lets plan validation require one without hard-coding names.
    is_baseline: bool = False
    # Whether the model needs numeric input. Tree ensembles in sklearn do too,
    # but stating it per model keeps the preprocessing rules data-driven
    # rather than a chain of `if model_key == ...`.
    requires_numeric_features: bool = True
    notes: str = ""


_CLASSIFICATION = frozenset({"binary_classification", "multiclass_classification"})
_REGRESSION = frozenset({"regression"})
_ALL_TASKS = _CLASSIFICATION | _REGRESSION


_MODELS: tuple[ModelSpec, ...] = (
    # --- baselines ------------------------------------------------------------
    ModelSpec(
        key="majority_class_baseline",
        display_name="Majority-class baseline",
        supported_tasks=_CLASSIFICATION,
        is_baseline=True,
        notes=(
            "Always predicts the most frequent class. On an imbalanced target this "
            "scores high accuracy while being useless, which is exactly why it must "
            "be run: it is the number that exposes accuracy as the wrong metric."
        ),
    ),
    ModelSpec(
        key="mean_baseline",
        display_name="Mean-prediction baseline",
        supported_tasks=_REGRESSION,
        is_baseline=True,
        notes="Always predicts the training mean. R^2 of 0 by construction.",
    ),
    # --- classification -------------------------------------------------------
    ModelSpec(
        key="logistic_regression",
        display_name="Logistic regression",
        supported_tasks=_CLASSIFICATION,
        hyperparameters=(
            HyperparameterSpec("C", "float", 1.0, minimum=1e-4, maximum=1e4),
            HyperparameterSpec("max_iter", "int", 1000, minimum=50, maximum=10_000),
            HyperparameterSpec("class_weight", "str", "none", choices=("none", "balanced")),
        ),
        notes="Linear, fast, and interpretable — the right first candidate on tabular data.",
    ),
    ModelSpec(
        key="random_forest_classifier",
        display_name="Random forest classifier",
        supported_tasks=_CLASSIFICATION,
        hyperparameters=(
            HyperparameterSpec("n_estimators", "int", 200, minimum=10, maximum=1000),
            HyperparameterSpec("max_depth", "int", 12, minimum=1, maximum=64),
            HyperparameterSpec("min_samples_leaf", "int", 1, minimum=1, maximum=1000),
            HyperparameterSpec("class_weight", "str", "none", choices=("none", "balanced")),
        ),
    ),
    ModelSpec(
        key="gradient_boosting_classifier",
        display_name="Gradient boosting classifier",
        supported_tasks=_CLASSIFICATION,
        hyperparameters=(
            HyperparameterSpec("n_estimators", "int", 200, minimum=10, maximum=1000),
            HyperparameterSpec("learning_rate", "float", 0.1, minimum=1e-3, maximum=1.0),
            HyperparameterSpec("max_depth", "int", 3, minimum=1, maximum=32),
        ),
    ),
    # --- regression -----------------------------------------------------------
    ModelSpec(
        key="ridge_regression",
        display_name="Ridge regression",
        supported_tasks=_REGRESSION,
        hyperparameters=(HyperparameterSpec("alpha", "float", 1.0, minimum=1e-6, maximum=1e6),),
    ),
    ModelSpec(
        key="random_forest_regressor",
        display_name="Random forest regressor",
        supported_tasks=_REGRESSION,
        hyperparameters=(
            HyperparameterSpec("n_estimators", "int", 200, minimum=10, maximum=1000),
            HyperparameterSpec("max_depth", "int", 12, minimum=1, maximum=64),
            HyperparameterSpec("min_samples_leaf", "int", 1, minimum=1, maximum=1000),
        ),
    ),
    ModelSpec(
        key="gradient_boosting_regressor",
        display_name="Gradient boosting regressor",
        supported_tasks=_REGRESSION,
        hyperparameters=(
            HyperparameterSpec("n_estimators", "int", 200, minimum=10, maximum=1000),
            HyperparameterSpec("learning_rate", "float", 0.1, minimum=1e-3, maximum=1.0),
            HyperparameterSpec("max_depth", "int", 3, minimum=1, maximum=32),
        ),
    ),
)

MODELS: dict[str, ModelSpec] = {spec.key: spec for spec in _MODELS}

# The literal type the Pydantic schema uses. Derived from the registry rather
# than written out again, so a model can never exist in one and not the other
# — the drift that would let the schema advertise something nothing can run.
MODEL_KEYS: tuple[str, ...] = tuple(sorted(MODELS))


def resolve(model_key: str) -> ModelSpec:
    """Look up a model, or refuse.

    The whole security property in three lines. Note what is absent: no
    import, no `getattr`, no path parsing, no fallback to "try it and see".
    An unknown key is an error, not an opportunity.
    """
    spec = MODELS.get(model_key)
    if spec is None:
        raise InvalidInputError(
            "model is not on the allow-list",
            # The allowed keys are safe to return: they are a fixed, public
            # list, and an LLM reprompt needs them to correct itself. That is
            # the opposite of the ProblemSpec case, where echoing the dataset
            # schema would have fed user data back into a prompt.
            details={"model_key": model_key, "allowed": list(MODEL_KEYS)},
        )
    return spec


def models_for_task(task_type: str) -> tuple[ModelSpec, ...]:
    return tuple(spec for spec in _MODELS if task_type in spec.supported_tasks)


def baselines_for_task(task_type: str) -> tuple[ModelSpec, ...]:
    return tuple(spec for spec in models_for_task(task_type) if spec.is_baseline)


# --- metrics ------------------------------------------------------------------
#
# Metrics live beside models because the same coverage rule applies: a metric
# the schema accepts and nothing computes is a promise the system breaks at
# execution time.


@dataclass(frozen=True)
class MetricSpec:
    key: str
    display_name: str
    supported_tasks: frozenset[str]
    # True when a larger value is better. Week 11's Skeptic compares a
    # candidate against a baseline and cannot do that without knowing the
    # direction — and hard-coding "higher is better" would silently invert
    # every error metric.
    greater_is_better: bool
    # Whether the metric is trustworthy under class imbalance. Used by plan
    # validation to reject accuracy as the primary metric on a skewed target,
    # which is the single most common way a tabular result is oversold.
    robust_to_imbalance: bool = True
    notes: str = ""


_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        key="roc_auc",
        display_name="ROC AUC",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
        notes="Threshold-free ranking quality. Optimistic on heavy imbalance.",
    ),
    MetricSpec(
        key="pr_auc",
        display_name="Precision-recall AUC",
        supported_tasks=frozenset({"binary_classification"}),
        greater_is_better=True,
        notes="The right headline metric for a rare positive class.",
    ),
    MetricSpec(
        key="f1",
        display_name="F1",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
    ),
    MetricSpec(
        key="precision",
        display_name="Precision",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
    ),
    MetricSpec(
        key="recall",
        display_name="Recall",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
    ),
    MetricSpec(
        key="balanced_accuracy",
        display_name="Balanced accuracy",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
    ),
    MetricSpec(
        key="accuracy",
        display_name="Accuracy",
        supported_tasks=_CLASSIFICATION,
        greater_is_better=True,
        robust_to_imbalance=False,
        notes=(
            "Allowed as a reported metric, refused as the primary one on an "
            "imbalanced target: 95% accuracy on a 5% positive class is the "
            "majority-class baseline wearing a result's clothes."
        ),
    ),
    MetricSpec(
        key="rmse",
        display_name="Root mean squared error",
        supported_tasks=_REGRESSION,
        greater_is_better=False,
    ),
    MetricSpec(
        key="mae",
        display_name="Mean absolute error",
        supported_tasks=_REGRESSION,
        greater_is_better=False,
    ),
    MetricSpec(
        key="r2",
        display_name="R squared",
        supported_tasks=_REGRESSION,
        greater_is_better=True,
    ),
)

METRICS: dict[str, MetricSpec] = {spec.key: spec for spec in _METRICS}
METRIC_KEYS: tuple[str, ...] = tuple(sorted(METRICS))


def resolve_metric(metric_key: str) -> MetricSpec:
    spec = METRICS.get(metric_key)
    if spec is None:
        raise InvalidInputError(
            "metric is not on the allow-list",
            details={"metric": metric_key, "allowed": list(METRIC_KEYS)},
        )
    return spec


def metrics_for_task(task_type: str) -> tuple[MetricSpec, ...]:
    return tuple(spec for spec in _METRICS if task_type in spec.supported_tasks)


# --- preprocessing and validation strategies ----------------------------------

PREPROCESSING_KINDS: tuple[str, ...] = (
    "drop_columns",
    "impute_numeric",
    "impute_categorical",
    "one_hot_encode",
    "standard_scale",
)

VALIDATION_STRATEGIES: tuple[str, ...] = (
    "kfold",
    "stratified_kfold",
    "time_series_split",
)

# Strategies that shuffle rows across the time axis. Named as data rather than
# checked inline, because plan validation's most important rule — refusing
# random splitting on temporal data — has to enumerate exactly this set.
RANDOM_SPLIT_STRATEGIES: frozenset[str] = frozenset({"kfold", "stratified_kfold"})

# Strategies that need discrete classes to stratify on.
CLASSIFICATION_ONLY_STRATEGIES: frozenset[str] = frozenset({"stratified_kfold"})


def supported_task_types() -> frozenset[str]:
    return _ALL_TASKS


@dataclass(frozen=True)
class RegistryCoverage:
    """What the registry claims to support, for the coverage test.

    Exists so `tests/unit/test_model_registry.py` can assert that every enum
    value the `PlanSpec` schema accepts is backed by an entry here — and,
    from week 9, that every entry has an executor. A broad schema is only safe
    if breadth is checked rather than asserted in a docstring.
    """

    model_keys: frozenset[str] = field(default_factory=lambda: frozenset(MODEL_KEYS))
    metric_keys: frozenset[str] = field(default_factory=lambda: frozenset(METRIC_KEYS))
    task_types: frozenset[str] = field(default_factory=lambda: _ALL_TASKS)


def coverage() -> RegistryCoverage:
    return RegistryCoverage()
