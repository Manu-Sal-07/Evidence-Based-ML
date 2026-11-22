"""The model and metric registry, read-only.

`domain/model_registry.py` is the single source of truth for every model key
and metric key the Planner is allowed to propose (CLAUDE.md §6: `model_key`
is an allow-listed string resolved by a factory, never `importlib`) — this
route exposes that same list, display names included, so the frontend can
render a plan's `model_key: "random_forest_classifier"` as "Random forest
classifier" without hand-maintaining a second copy of names that could drift
from the one the backend actually enforces.

No write route, ever: this list is a deployment constant, not a per-user
resource, and changing it means adding a `ModelSpec`/`MetricSpec` in code —
the same allow-list-by-code-review that keeps a plan's `model_key` from ever
becoming attacker- or LLM-controlled.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser
from app.domain.model_registry import METRICS, MODELS

router = APIRouter(prefix="/api/v1/model-registry", tags=["registry"])


class ModelSpecResponse(BaseModel):
    key: str
    display_name: str
    supported_tasks: list[str]
    is_baseline: bool


class MetricSpecResponse(BaseModel):
    key: str
    display_name: str
    supported_tasks: list[str]
    greater_is_better: bool


class ModelRegistryResponse(BaseModel):
    models: list[ModelSpecResponse]
    metrics: list[MetricSpecResponse]


@router.get("", response_model=ModelRegistryResponse)
def get_model_registry(user: CurrentUser) -> ModelRegistryResponse:
    return ModelRegistryResponse(
        models=[
            ModelSpecResponse(
                key=spec.key,
                display_name=spec.display_name,
                supported_tasks=sorted(spec.supported_tasks),
                is_baseline=spec.is_baseline,
            )
            for spec in sorted(MODELS.values(), key=lambda s: s.key)
        ],
        metrics=[
            MetricSpecResponse(
                key=spec.key,
                display_name=spec.display_name,
                supported_tasks=sorted(spec.supported_tasks),
                greater_is_better=spec.greater_is_better,
            )
            for spec in sorted(METRICS.values(), key=lambda s: s.key)
        ],
    )
