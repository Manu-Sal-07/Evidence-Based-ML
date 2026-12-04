"""Size bounds on the engine's specs are for hostile input, not for plausible keys."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.audit.analysis.models import InterventionSpec


def test_an_entity_key_made_of_every_static_column_is_accepted() -> None:
    """Found by the Week 5 benchmark: `entity_bc_a` repeats 30 float columns per entity, and the
    old cap of 20 made the whole audit crash with a ValidationError."""
    spec = InterventionSpec(kind="GROUP_SPLIT", columns=[f"c{i}" for i in range(30)])

    assert len(spec.columns) == 30


def test_a_hostile_number_of_columns_is_still_refused() -> None:
    with pytest.raises(ValidationError):
        InterventionSpec(kind="GROUP_SPLIT", columns=[f"c{i}" for i in range(2001)])
