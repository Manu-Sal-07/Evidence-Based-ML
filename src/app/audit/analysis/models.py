"""What crosses the sandbox boundary, in both directions. Plain JSON.

The result is parsed by the parent from a file written by a process that has
just unpickled objects produced by untrusted code, so it is validated as hostile:
strict types, no extra fields, bounded size.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.audit.reconstruct.plan import ReconstructionPlan

#: The plan's fidelity bar: a replay further than this from the claimed score
#: means the reconstruction is not faithful, and structural interventions are
#: marked UNVERIFIABLE instead of guessed.
FIDELITY_TOLERANCE = 0.005
MAX_RESULT_BYTES = 1_000_000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


CheckKind = Literal[
    "TARGET_PROXY_COLUMN", "ENTITY_OVERLAP", "TIME_ORDER_IGNORED", "CROSS_SPLIT_DUPLICATES"
]
Intervention = Literal["DROP_COLUMN", "GROUP_SPLIT", "TIME_SPLIT", "DEDUPLICATE_THEN_SPLIT"]


class DataFinding(_Strict):
    kind: CheckKind
    intervention: Intervention
    summary: str
    columns: list[str] = Field(default_factory=list)
    #: The number that justified raising it, so a report can show it.
    measure: float
    detail: dict[str, Any] = Field(default_factory=dict)


class DataChecksResult(_Strict):
    findings: list[DataFinding] = Field(default_factory=list)
    #: Why the checks could not run, if they could not.
    skipped: str | None = None
    rows: int = 0
    folds: int = 0


class ReplayRequest(_Strict):
    plan: ReconstructionPlan
    tolerance: float = FIDELITY_TOLERANCE
    #: Run the data checks too (only meaningful once the replay reproduced).
    data_checks: bool = True
    #: User-confirmed entity column(s); inferred from the features when absent.
    entity_columns: list[str] | None = None


class Coverage(_Strict):
    """How much of the pipeline was reconstructed. Always reported, so a
    reader can judge the evidence behind a verdict."""

    split_kind: Literal["holdout", "cv", "none"] = "none"
    pre_split_steps: list[str] = Field(default_factory=list)
    post_split_steps: list[str] = Field(default_factory=list)
    final_estimator: str | None = None
    metric: str | None = None
    #: Capture items the replay needed but could not load.
    missing_items: list[str] = Field(default_factory=list)


class ReplayResult(_Strict):
    status: Literal["reproduced", "diverged", "unverifiable"]
    replayed_score: float | None = None
    claimed_score: float | None = None
    abs_diff: float | None = None
    tolerance: float = FIDELITY_TOLERANCE
    reason: str | None = None
    coverage: Coverage = Field(default_factory=Coverage)
    data: DataChecksResult | None = None

    @property
    def structural_interventions_allowed(self) -> bool:
        return self.status == "reproduced"


# --- interventions ---------------------------------------------------------------------

#: The allow-list of what the engine can do (ADR-003's pattern, ADR-016's rule: no LLM-written
#: code ever runs). A spec naming anything else fails validation before it reaches the worker.
ImplementedIntervention = Literal[
    "MOVE_TRANSFORMERS_INTO_FOLDS",
    "MOVE_RESAMPLING_INTO_FOLDS",
    "DROP_COLUMN",
    "GROUP_SPLIT",
    "TIME_SPLIT",
    "DEDUPLICATE_THEN_SPLIT",
]

#: Repeats of the user's protocol vs the fixed protocol. Paired by repeat index.
DEFAULT_REPEATS = 10
MAX_REPEATS = 50
MAX_SPECS = 16


class InterventionSpec(_Strict):
    kind: ImplementedIntervention
    #: Column names the intervention acts on (drop / group by / order by). Bounded.
    # An entity key can be every static attribute of a row (30 columns in the benchmark's
    # `entity_bc_a`), so this is a hostile-size bound like `PipelineDescription.columns`, not a
    # statement about plausible keys. The first value, 20, crashed an audit the benchmark found.
    columns: list[Annotated[str, Field(max_length=200)]] = Field(
        default_factory=list, max_length=2000
    )


class InterveneRequest(_Strict):
    plan: ReconstructionPlan
    specs: list[InterventionSpec] = Field(max_length=MAX_SPECS)
    repeats: int = Field(default=DEFAULT_REPEATS, ge=2, le=MAX_REPEATS)
    #: `each`: measure every spec alone against the user's protocol.
    #: `combined`: apply all specs together, in the fixed order, as one fixed protocol.
    mode: Literal["each", "combined"] = "each"


class Measurement(_Strict):
    """Per-repeat scores. The worker reports numbers; the policy (in the parent) judges them."""

    specs: list[InterventionSpec]
    status: Literal["measured", "unverifiable"]
    #: Score of the user's own protocol on each repeat, and of the fixed protocol, same repeats.
    user_scores: list[float] = Field(default_factory=list)
    fixed_scores: list[float] = Field(default_factory=list)
    reason: str | None = None
    #: What varied between repeats, so a reader knows what the interval is an interval *of*.
    varies: Literal["split_and_model_seed", "model_seed_only"] = "split_and_model_seed"


class InterveneResult(_Strict):
    measurements: list[Measurement]


# --- pipeline description (input to the reference-pipeline generator) --------------------

Scalar = str | int | float | bool | None
#: A public import path such as `sklearn.preprocessing.StandardScaler`. Validated again in the
#: parent before it is ever written into generated code.
_CLASS_PATH = r"^(sklearn|imblearn)(\.[a-z_][a-z0-9_]*)+\.[A-Z][A-Za-z0-9_]*$"


class StepDescription(_Strict):
    cls: str = Field(pattern=_CLASS_PATH, max_length=200)
    #: Only plain values survive; an estimator-valued or array-valued parameter is listed in
    #: `omitted` so the generated script says so instead of silently using a default.
    params: dict[
        Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=100)], Scalar
    ] = Field(default_factory=dict, max_length=60)
    omitted: list[str] = Field(default_factory=list, max_length=60)


class SplitDescription(_Strict):
    kind: Literal["holdout", "cv"]
    #: The user's splitter (cv only), if it could be described.
    splitter: StepDescription | None = None
    n_splits: int | None = Field(default=None, ge=2, le=1000)


class PipelineDescription(_Strict):
    pre: list[StepDescription] = Field(default_factory=list, max_length=20)
    post: list[StepDescription] = Field(default_factory=list, max_length=20)
    final: StepDescription | None = None
    split: SplitDescription | None = None
    metric: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=100)
    n_rows: int = 0
    columns: list[Annotated[str, Field(max_length=200)]] = Field(
        default_factory=list, max_length=2000
    )
    #: Steps that could not be described (not a public sklearn/imblearn class).
    undescribed: list[str] = Field(default_factory=list, max_length=20)


class DescribeRequest(_Strict):
    plan: ReconstructionPlan


class DescribeResult(_Strict):
    description: PipelineDescription | None = None
    reason: str | None = None
