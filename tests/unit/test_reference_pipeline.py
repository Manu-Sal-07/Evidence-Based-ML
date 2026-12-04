"""The generated reference pipeline: valid, inert for hostile input, and actually runnable."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.audit.analysis.models import PipelineDescription, SplitDescription, StepDescription
from app.audit.judge.verdict import AuditResult, Finding, FindingStatus, Verdict
from app.audit.report.reference import generate_reference_pipeline

HOSTILE = "a'); __import__('os').system('echo pwned'); ('"


def _description(columns=None, **kw) -> PipelineDescription:
    return PipelineDescription(
        pre=[
            StepDescription(cls="sklearn.preprocessing.StandardScaler", params={"with_mean": True})
        ],
        final=StepDescription(
            cls="sklearn.linear_model.LogisticRegression",
            params={"max_iter": 200, "C": 1.0},
            omitted=["class_weight_array"],
        ),
        split=SplitDescription(kind="cv", n_splits=5),
        metric="roc_auc",
        columns=columns or ["a", "b", "c"],
        **kw,
    )


def _result(findings: list[Finding], description: PipelineDescription | None) -> AuditResult:
    return AuditResult(
        verdict=Verdict.INFLATED,
        claimed_score=0.9,
        corrected_score=0.7,
        findings=findings,
        pipeline=description,
    )


def _confirmed(kind: str, columns: list[str]) -> Finding:
    return Finding(intervention=kind, columns=columns, status=FindingStatus.CONFIRMED, summary="s")


def _runnable(script: str, frame: pd.DataFrame, target: pd.Series) -> dict:
    """Swap the data placeholders for real data, run the script, return its namespace."""
    patched = script.replace("X: pd.DataFrame = ...", "X = _X").replace(
        "y: pd.Series = ...", "y = _y"
    )
    namespace: dict = {"_X": frame.copy(), "_y": target.copy()}
    exec(compile(patched, "<generated>", "exec"), namespace)  # noqa: S102 - our own generator's output
    return namespace


def _data(n: int = 300):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    return frame, pd.Series((frame["a"] + rng.normal(size=n) > 0).astype(int))


def test_the_script_parses_and_runs_on_real_data_with_every_fix_applied() -> None:
    frame, target = _data()
    frame["customer"] = np.repeat(np.arange(60), 5)
    frame["day"] = np.arange(len(frame))
    frame["leaky"] = target * 3.0
    description = _description(columns=list(frame.columns))
    findings = [
        _confirmed("DROP_COLUMN", ["leaky"]),
        _confirmed("GROUP_SPLIT", ["customer"]),
        _confirmed("DEDUPLICATE_THEN_SPLIT", []),
    ]

    script = generate_reference_pipeline(_result(findings, description), "nb.ipynb")

    assert script is not None
    ast.parse(script)
    namespace = _runnable(script, frame, target)
    assert "leaky" not in namespace["X"].columns
    assert len(namespace["scores"]) == 25  # 5 seeds x 5 folds


def test_time_fix_orders_rows_and_uses_a_time_series_split() -> None:
    frame, target = _data()
    frame["day"] = np.arange(len(frame))[::-1]  # deliberately shuffled out of order

    script = generate_reference_pipeline(
        _result([_confirmed("TIME_SPLIT", ["day"])], _description(columns=list(frame.columns))), "n"
    )

    assert script is not None and "TimeSeriesSplit" in script
    namespace = _runnable(script, frame, target)
    assert namespace["X"]["day"].is_monotonic_increasing


def test_hostile_column_names_become_inert_string_literals() -> None:
    frame, target = _data()
    frame[HOSTILE] = 1.0
    script = generate_reference_pipeline(
        _result([_confirmed("DROP_COLUMN", [HOSTILE])], _description(columns=list(frame.columns))),
        "n",
    )

    assert script is not None
    tree = ast.parse(script)
    calls = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "__import__" not in calls and "system" not in script.replace(repr(HOSTILE), "")
    namespace = _runnable(script, frame, target)
    assert HOSTILE not in namespace["X"].columns  # dropped by name, not executed


def test_a_class_path_outside_sklearn_and_imblearn_cannot_be_described() -> None:
    for bad in (
        "os.system",
        "sklearn.x.__import__",
        "builtins.eval",
        "sklearn.preprocessing.StandardScaler; import os",
    ):
        with pytest.raises(ValidationError):
            StepDescription(cls=bad)


def test_non_scalar_parameters_are_called_out_not_silently_defaulted() -> None:
    script = generate_reference_pipeline(_result([], _description()), "n")

    assert (
        script is not None and "class_weight_array" in script and "left at their defaults" in script
    )


def test_no_description_means_no_script() -> None:
    assert generate_reference_pipeline(_result([], None), "n") is None


@pytest.mark.parametrize(
    "name",
    [
        'x""";__import__("os").system("echo pwned");"""y.py',
        "x'''; import os; os.system('echo pwned') #.py",
        "line1\nimport os\nos.system('echo pwned')\n.py",
        " import os .py",
    ],
)
def test_a_hostile_source_file_name_cannot_inject_code_into_the_script(name: str) -> None:
    """File names with quotes and newlines are legal on Linux and macOS. The name is
    untrusted text, so it may appear only in a comment, with everything unusual removed."""
    script = generate_reference_pipeline(_result([], _description()), name)

    assert script is not None
    tree = ast.parse(script)
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not {c for c in calls if "system" in c or "__import__" in c or c.startswith("os.")}
    assert not any(
        isinstance(n, ast.Import) and any(a.name == "os" for a in n.names) for n in ast.walk(tree)
    )


def test_non_finite_float_parameters_are_omitted_not_emitted_as_bare_names() -> None:
    from sklearn.linear_model import LogisticRegression

    from app.audit.analysis.describe import describe_step

    step = describe_step(LogisticRegression(C=float("inf")))

    assert step is not None and "C" not in step.params and "C" in step.omitted
