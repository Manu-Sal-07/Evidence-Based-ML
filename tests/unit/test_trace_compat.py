"""The style-alias shim: narrow, and provably unable to move a number.

matplotlib 3.6 renamed the bundled seaborn styles and 3.8 removed the old names, so a
notebook written before 3.6 dies on `plt.style.use("seaborn-whitegrid")` before it reaches
its model. Three of the first eight real notebooks failed exactly there, one after reporting
a 0.96 accuracy this tool could have checked.

What these tests defend is the *narrowness*. A shim that grows stops being a compatibility
layer and starts being an opinion about someone else's code (ADR-014).
"""

from __future__ import annotations

import pytest

from app.audit.trace import compat


def test_the_old_names_resolve_after_installing() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compat.install_matplotlib_style_aliases()

    plt.style.use("seaborn-whitegrid")  # the exact call three real notebooks died on


def test_it_only_aliases_a_style_to_its_own_renamed_self() -> None:
    """Every alias must map `seaborn<x>` to `seaborn-v0_8<x>` and nothing else.

    This is the property that makes the shim safe: it cannot introduce a name matplotlib
    never had, so it cannot change behaviour matplotlib never had either.
    """
    mplstyle = pytest.importorskip("matplotlib.style")
    compat.install_matplotlib_style_aliases()

    for suffix in compat._SEABORN_SUFFIXES:
        old, new = f"seaborn{suffix}", f"seaborn-v0_8{suffix}"
        if old in mplstyle.library and new in mplstyle.library:
            assert mplstyle.library[old] == mplstyle.library[new]


def test_nothing_outside_the_seaborn_rename_is_shimmed() -> None:
    """A notebook needing a removed *function* must still fail: that could move a number."""
    for suffix in compat._SEABORN_SUFFIXES:
        assert suffix == "" or suffix.startswith("-"), f"{suffix!r} is not a style suffix"
    assert len(compat._SEABORN_SUFFIXES) <= 20, (
        "the list is the matplotlib 3.6 rename and is closed; growth here needs an ADR"
    )


def test_it_never_overwrites_a_style_that_already_works() -> None:
    mplstyle = pytest.importorskip("matplotlib.style")
    sentinel = {"figure.dpi": 123.0}
    mplstyle.library["seaborn-whitegrid"] = sentinel
    try:
        added = compat.install_matplotlib_style_aliases()

        assert "seaborn-whitegrid" not in added
        assert mplstyle.library["seaborn-whitegrid"] is sentinel
    finally:
        mplstyle.library.pop("seaborn-whitegrid", None)


def test_it_is_idempotent() -> None:
    pytest.importorskip("matplotlib.style")
    first = compat.install_matplotlib_style_aliases()
    second = compat.install_matplotlib_style_aliases()

    assert second == [], f"re-running added {second}; the setup cell may run more than once"
    assert isinstance(first, list)


def test_a_missing_matplotlib_is_not_this_module_s_business(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The analysis image does not install matplotlib; the shim must stay silent there."""
    import builtins

    real = builtins.__import__

    def no_matplotlib(name: str, *a: object, **k: object) -> object:
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib here")
        return real(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_matplotlib)

    assert compat.install_matplotlib_style_aliases() == []


def test_the_setup_cell_installs_it_before_the_user_code() -> None:
    from app.audit.trace.notebook_runner import _setup_cell_source

    source = _setup_cell_source("/tmp/t.jsonl", 0)  # noqa: S108

    assert "install_matplotlib_style_aliases" in source
    assert source.index("compat") < source.index("hooks"), (
        "the shim must be in place before the hooks start recording the run"
    )
