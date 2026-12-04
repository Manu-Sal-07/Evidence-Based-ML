"""Report rendering and the CLI. Canned results keep these fast; one real run proves the wiring."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from app.audit import cli
from app.audit.analysis.models import Coverage, ReplayResult
from app.audit.judge.verdict import AuditResult, Finding, FindingStatus, Verdict
from app.audit.report.render import EXIT_CODES, md_escape, render_html, render_json, render_markdown

HOSTILE = "<script>alert(1)</script> x](http://evil.test) `rm -rf`"


def _result(verdict: Verdict = Verdict.INFLATED) -> AuditResult:
    return AuditResult(
        verdict=verdict,
        claimed_score=0.9,
        corrected_score=0.6,
        findings=[
            Finding(
                intervention="DROP_COLUMN",
                columns=[HOSTILE],
                status=FindingStatus.CONFIRMED,
                measured_drop=0.3,
                ci_low=0.28,
                ci_high=0.32,
                repeats=10,
                varies="model_seed_only",
                summary=f"'{HOSTILE}' says far more about the target",
            ),
            Finding(
                intervention="GROUP_SPLIT",
                status=FindingStatus.UNVERIFIABLE,
                summary="s",
                detail={"reason": HOSTILE},
            ),
        ],
        replay=ReplayResult(
            status="reproduced",
            replayed_score=0.9,
            claimed_score=0.9,
            abs_diff=0.0,
            coverage=Coverage(split_kind="cv", final_estimator="RandomForestClassifier"),
        ),
        notes=[HOSTILE],
    )


def test_html_never_contains_executable_markup_from_a_column_name() -> None:
    html = render_html(_result(), HOSTILE)

    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "default-src 'none'" in html, "the report must not load or run anything"


def test_markdown_neutralises_links_code_and_html_from_untrusted_text() -> None:
    md = render_markdown(_result(), "nb.ipynb")

    # Each hostile construct may appear only with its first character backslash-escaped.
    assert not re.search(r"(?<!\\)<script>", md)
    assert not re.search(r"(?<!\\)\]\(http", md)
    assert not re.search(r"(?<!\\)`rm", md)
    assert md_escape("a|b") == r"a\|b"


def test_the_report_states_the_measurement_and_the_seed_only_caveat() -> None:
    md = render_markdown(_result(), "nb.ipynb")

    assert "CONFIRMED" in md and "+0.300" in md and "[+0.280, +0.320]" in md
    assert "only the model's seed" in md
    assert "Not measured because" in md


def test_json_carries_the_exit_code_and_a_schema_version() -> None:
    document = json.loads(render_json(_result(), "nb.ipynb"))

    assert document["schema_version"] == 1 and document["exit_code"] == 1
    assert document["result"]["verdict"] == "INFLATED"


@pytest.mark.parametrize(
    ("verdict", "code"),
    [(Verdict.TRUSTWORTHY, 0), (Verdict.INFLATED, 1), (Verdict.UNVERIFIABLE, 2)],
)
def test_cli_exit_code_follows_the_verdict(monkeypatch, tmp_path, verdict, code) -> None:
    monkeypatch.setattr(cli, "run_audit", lambda *a, **k: _result(verdict))
    notebook = tmp_path / "n.py"
    notebook.write_text("print(1)", encoding="utf-8")

    outcome = CliRunner().invoke(cli.app, ["audit", str(notebook), "--out", str(tmp_path / "o")])

    assert outcome.exit_code == code == EXIT_CODES[verdict]
    assert {p.name for p in (tmp_path / "o").iterdir()} == {
        "edml_report.md",
        "edml_report.html",
        "edml_result.json",
    }


def test_cli_json_mode_prints_json_and_writes_no_files(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli, "run_audit", lambda *a, **k: _result())
    notebook = tmp_path / "n.py"
    notebook.write_text("print(1)", encoding="utf-8")

    outcome = CliRunner().invoke(
        cli.app, ["audit", str(notebook), "--json", "--out", str(tmp_path / "o")]
    )

    assert json.loads(outcome.stdout)["exit_code"] == 1
    assert not (tmp_path / "o").exists()


def test_an_internal_failure_is_one_line_and_exit_3_never_a_traceback(
    monkeypatch, tmp_path
) -> None:
    def boom(*a, **k):
        raise RuntimeError("secret internal path C:/x/y")

    monkeypatch.setattr(cli, "run_audit", boom)
    notebook = tmp_path / "n.py"
    notebook.write_text("print(1)", encoding="utf-8")

    outcome = CliRunner().invoke(cli.app, ["audit", str(notebook)])

    assert outcome.exit_code == 3
    assert "Traceback" not in outcome.output and outcome.output.count("\n") <= 2


def test_cli_rejects_a_file_that_is_not_a_notebook_or_script(tmp_path) -> None:
    other = tmp_path / "data.csv"
    other.write_text("a,b", encoding="utf-8")

    assert CliRunner().invoke(cli.app, ["audit", str(other)]).exit_code == 3


def test_the_installed_command_audits_a_real_notebook_end_to_end() -> None:
    clean = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks" / "clean.ipynb"

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "app.audit.cli", "audit", str(clean), "--json"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 0, done.stderr[-500:]
    document = json.loads(done.stdout[done.stdout.index("{") :])
    assert document["result"]["verdict"] == "TRUSTWORTHY"


def _nb(tmp_path: Path) -> Path:
    notebook = tmp_path / "n.py"
    notebook.write_text("print(1)", encoding="utf-8")
    return notebook


def test_llm_flag_without_a_configured_model_is_exit_3_and_one_line(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli, "LLM_FACTORY", None)

    outcome = CliRunner().invoke(cli.app, ["audit", str(_nb(tmp_path)), "--llm"])

    assert outcome.exit_code == 3 and "--llm" in outcome.output


def test_llm_flag_wraps_the_model_in_the_token_budget_and_turns_the_node_on(
    monkeypatch, tmp_path
) -> None:
    from app.audit.llm.budget import TokenBudgetLLM
    from app.infrastructure.llm.stub import StubLLM

    seen: dict = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return _result(Verdict.TRUSTWORTHY)

    monkeypatch.setattr(cli, "run_audit", fake_run)
    monkeypatch.setattr(cli, "LLM_FACTORY", lambda: StubLLM([]))

    CliRunner().invoke(
        cli.app,
        [
            "audit",
            str(_nb(tmp_path)),
            "--llm",
            "--llm-budget",
            "5000",
            "--out",
            str(tmp_path / "o"),
        ],
    )

    assert seen["use_llm"] is True and isinstance(seen["llm"], TokenBudgetLLM)
    assert seen["llm"].remaining == 5000


def test_without_llm_no_model_is_built_even_if_a_factory_exists(monkeypatch, tmp_path) -> None:
    built: list[bool] = []
    monkeypatch.setattr(cli, "LLM_FACTORY", lambda: built.append(True))
    monkeypatch.setattr(cli, "run_audit", lambda *a, **k: _result(Verdict.TRUSTWORTHY))

    CliRunner().invoke(cli.app, ["audit", str(_nb(tmp_path)), "--out", str(tmp_path / "o")])

    assert built == []


def test_the_entity_prompt_returns_columns_or_none_to_accept(monkeypatch) -> None:
    question = {"inferred": ["a"], "message": "m"}
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: " cust , day ")
    assert cli._ask_entity(question) == ["cust", "day"]
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: "")
    assert cli._ask_entity(question) is None


def test_the_llm_environment_defaults_to_nothing_and_fails_loud() -> None:
    from app.edml import build_llm_from_env

    with pytest.raises(ValueError, match="EDML_LLM_PROVIDER"):
        build_llm_from_env({})
    with pytest.raises(ValueError, match="EDML_LLM_API_KEY"):
        build_llm_from_env({"EDML_LLM_PROVIDER": "openai_compatible"})
    assert build_llm_from_env({"EDML_LLM_PROVIDER": "ollama"}) is not None
