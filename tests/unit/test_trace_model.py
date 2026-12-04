"""Claimed-score identification: pure, no kernel, no sklearn."""

from __future__ import annotations

import json
from pathlib import Path

from app.audit.trace.model import identify_claimed_score, load_events


def _metric(seq: int, value: float, depth: int = 0) -> dict:
    return {
        "seq": seq,
        "depth": depth,
        "call": "roc_auc_score",
        "metric": "roc_auc_score",
        "value": value,
    }


def test_the_printed_score_wins_over_a_later_unprinted_one() -> None:
    events = [_metric(0, 0.91), _metric(1, 0.55)]

    claimed = identify_claimed_score(events, "ROC AUC: 0.9100\n")

    assert claimed is not None
    assert claimed.value == 0.91 and claimed.source == "printed"
    assert claimed.alternatives == [0.55]


def test_with_nothing_printed_the_last_score_is_taken_and_marked_weak() -> None:
    claimed = identify_claimed_score([_metric(0, 0.6), _metric(1, 0.7)], "done\n")

    assert claimed is not None
    assert claimed.value == 0.7 and claimed.source == "traced"


def test_a_cross_validation_mean_is_a_candidate() -> None:
    event = {
        "seq": 0,
        "depth": 0,
        "call": "cross_val_score",
        "scoring": "roc_auc",
        "scores": [0.8, 0.9, 1.0],
    }

    claimed = identify_claimed_score([event], "mean 0.9\n")

    assert claimed is not None
    assert claimed.value == 0.9 and claimed.metric == "cv:roc_auc"


def test_scores_computed_inside_other_calls_are_not_candidates() -> None:
    """A metric called by a library at depth 1 is plumbing, not a claim."""
    assert identify_claimed_score([_metric(0, 0.9, depth=1)], "0.9") is None


def test_nothing_scored_means_no_guess() -> None:
    assert identify_claimed_score([], "hello 0.5") is None


def test_a_torn_last_line_from_a_killed_run_is_ignored(tmp_path: Path) -> None:
    trace = tmp_path / "t.jsonl"
    good = json.dumps({"seq": 2, "call": "fit"})
    trace.write_text(f'{good}\n{{"seq": 1, "call": "x"}}\n{{"seq": 3, "ca', encoding="utf-8")

    assert [e["seq"] for e in load_events(trace)] == [1, 2]
