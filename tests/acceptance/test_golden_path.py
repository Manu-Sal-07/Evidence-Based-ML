"""The week-0 golden-path acceptance test (CLAUDE.md §12, hld.md §4).

Deliberately red until V1 is done — hld.md §4 says so explicitly: "This is
the golden path. The week-0 acceptance test asserts exactly this and stays
red until V1 is done." Do not delete, skip, or xfail this test to make CI
green; update it in place, one phase at a time, as each part of the golden
path is actually implemented. A passing assertion here is a real system
capability, not a fixture pretending to be one.

Only phases with a contract hld.md already commits to are written as real
calls. Phases needing a decision hld.md marks "still open" (§9: auth
mechanism; there is also no documented investigation-status endpoint yet)
fail with a message naming exactly what's missing, rather than guessing at
API surface nobody has reviewed.
"""

import pytest

pytestmark = pytest.mark.acceptance


def test_golden_path_end_to_end() -> None:
    # Deliberately NOT wrapped in try/except ModuleNotFoundError: this import
    # must fail loudly and directly today. Catching it would let the test
    # pass silently the moment app.api.main exists, before any of the phases
    # below are actually written — a false green is worse than an honest red.
    from app.api.main import create_app  # noqa: F401  (Phase 1 — doesn't exist yet)

    # Reached only once Phase 1 lands. Expand this test phase by phase
    # instead of deleting this failure — it exists to stop a half-finished
    # test from reporting green.
    pytest.fail(
        "app.api.main:create_app now exists, but this test's HTTP/DB phases "
        "below have not been written yet. The golden path to implement: "
        "1) POST /api/v1/projects/{project_id}/datasets with the synthetic "
        "churn CSV (scripts/generate_synthetic_churn_dataset.py) -> 202 "
        "{dataset_id, status: PROFILING} (hld.md §4.1); "
        "2) wait for the profile_dataset job -> dataset_findings row with "
        "code=LEAKAGE_TEMPORAL, column_name=last_activity_date "
        "(data-model.md §3.2, ground truth in "
        "customer_churn.ground_truth.json); "
        "3) investigation reaches status=AWAITING_APPROVAL with a generated "
        "PlanSpec (hld.md §4.3); "
        "4) POST /api/v1/plans/{plan_id}/approve -> 202, resumes "
        "execute_plan from the LangGraph checkpoint (hld.md §4.4); "
        "5) skeptic_reports row exists with verdict IN (SUPPORTED, "
        "WEAKLY_SUPPORTED, UNSUPPORTED, CONTRADICTED) and findings "
        "referencing the planted temporal leak (data-model.md §3.6). "
        "Auth for step 1 is still an open decision (hld.md §9) — that ADR "
        "must land before this test can drive step 1 for real."
    )
