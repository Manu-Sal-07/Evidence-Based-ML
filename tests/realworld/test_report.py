"""The verification worksheet. The headline must be the human-verified count, never ours."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld import manifest, report  # noqa: E402


def _record(case_id: str, **over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": case_id,
        "page_url": f"https://example.test/{case_id}",
        "author": "someone",
        "licence": "MIT",
        "sha256": "a" * 64,
        "seconds": 12.3,
        "result": {
            "verdict": "INFLATED",
            "claimed_score": 0.95,
            "corrected_score": 0.71,
            "findings": [
                {
                    "intervention": "MOVE_TRANSFORMERS_INTO_FOLDS",
                    "status": "CONFIRMED",
                    "measured_drop": 0.24,
                    "ci_low": 0.19,
                    "ci_high": 0.29,
                    "repeats": 5,
                    "varies": "split_and_model_seed",
                    "summary": "s",
                }
            ],
            "notes": [],
        },
    }
    return base | over


@pytest.fixture
def paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    results, out, verdicts = tmp_path / "results", tmp_path / "out.md", tmp_path / "verified.json"
    results.mkdir()
    monkeypatch.setattr(report, "RESULTS", results)
    monkeypatch.setattr(report, "OUT", out)
    monkeypatch.setattr(report, "VERDICTS", verdicts)
    monkeypatch.setattr(report, "load", lambda: manifest.Manifest(cases=[]))
    return {"results": results, "out": out, "verdicts": verdicts}


def test_an_unreviewed_confirmed_finding_does_not_count(paths: dict[str, Path]) -> None:
    """The tool's own CONFIRMED is not evidence. ADR-021 clause 3 needs a person to agree."""
    (paths["results"] / "a.json").write_text(json.dumps(_record("a")), encoding="utf-8")

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "| CONFIRMED findings | 1 |" in text
    assert "| **CONFIRMED and human-verified** | **0** |" in text
    assert "**unreviewed**" in text


def test_a_human_agreement_is_what_raises_the_verified_count(paths: dict[str, Path]) -> None:
    (paths["results"] / "a.json").write_text(json.dumps(_record("a")), encoding="utf-8")
    paths["verdicts"].write_text(
        json.dumps({"a/MOVE_TRANSFORMERS_INTO_FOLDS": "agreed"}), encoding="utf-8"
    )

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "| **CONFIRMED and human-verified** | **1** |" in text
    assert "**unreviewed**" not in text


def test_a_human_disagreement_does_not_count_as_verified(paths: dict[str, Path]) -> None:
    """Reviewed and rejected must not be confused with reviewed and agreed."""
    (paths["results"] / "a.json").write_text(json.dumps(_record("a")), encoding="utf-8")
    paths["verdicts"].write_text(
        json.dumps({"a/MOVE_TRANSFORMERS_INTO_FOLDS": "rejected"}), encoding="utf-8"
    )

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "| **CONFIRMED and human-verified** | **0** |" in text
    assert "rejected" in text


def test_the_measurement_behind_each_finding_is_printed(paths: dict[str, Path]) -> None:
    """A reviewer needs the numbers to disagree with, not a verdict to accept."""
    (paths["results"] / "a.json").write_text(json.dumps(_record("a")), encoding="utf-8")

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "0.9500" in text and "0.7100" in text  # claimed and corrected
    assert "0.2400" in text  # the measured drop
    assert "[0.1900, 0.2900]" in text  # its confidence interval
    assert "| 5 |" in text and "split_and_model_seed" in text


def test_an_errored_audit_is_listed_not_counted_as_a_clean_notebook(
    paths: dict[str, Path],
) -> None:
    """An audit that errored is not an audit that found nothing -- the week's recurring lesson."""
    broken = {k: v for k, v in _record("b").items() if k != "result"}
    broken["error"] = "RuntimeError: the notebook did not run"
    (paths["results"] / "b.json").write_text(json.dumps(broken), encoding="utf-8")

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "| Audits that errored | 1 |" in text
    assert "## Audits that errored" in text
    assert "the notebook did not run" in text


def test_skipped_notebooks_are_reported_with_their_reason(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a sample excluded is part of its result."""
    case = manifest.NotebookCase(
        id="needs-a-csv",
        page_url="https://example.test/x",
        raw_url="https://example.test/x.ipynb",
        author="someone",
        licence="MIT",
        data="needs_data",
        sha256="b" * 64,
    )
    monkeypatch.setattr(report, "load", lambda: manifest.Manifest(cases=[case]))

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "## Not audited" in text
    # The recorded reason, not the bucket's wording: see Manifest.skipped.
    assert "no held-out evaluation" in text or "no train/test split" in text


def test_no_findings_still_produces_a_readable_table(paths: dict[str, Path]) -> None:
    clean = _record("c")
    clean["result"] = {
        "verdict": "TRUSTWORTHY",
        "claimed_score": 0.8,
        "corrected_score": 0.8,
        "findings": [],
        "notes": [],
    }
    (paths["results"] / "c.json").write_text(json.dumps(clean), encoding="utf-8")

    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "no CONFIRMED findings" in text
    assert "| Verdict TRUSTWORTHY | 1 |" in text


def test_a_suspected_finding_is_not_counted_as_confirmed(paths: dict[str, Path]) -> None:
    weak = _record("d")
    weak["result"]["findings"][0]["status"] = "SUSPECTED"  # type: ignore[index]
    (paths["results"] / "d.json").write_text(json.dumps(weak), encoding="utf-8")

    report.main()

    assert "| CONFIRMED findings | 0 |" in paths["out"].read_text(encoding="utf-8")


def test_the_report_says_it_is_separate_from_the_synthetic_benchmark(
    paths: dict[str, Path],
) -> None:
    """ADR-020: real-notebook results are reported separately and never averaged in."""
    report.main()
    text = paths["out"].read_text(encoding="utf-8")

    assert "separately" in text
    assert "REPOS.md" in text  # the selection bias is one click away
