"""The Jupyter magic: session capture is a pure function; one real run proves the wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audit.magic import _parse, audit_magic, session_script


def test_magics_shell_escapes_and_the_audit_line_are_dropped_from_the_session_script() -> None:
    cells = [
        "import numpy as np\n%matplotlib inline\n!pip list",
        "%audit",
        "%%time\nx = 1",
        "x = 2\n?np",
        "get_ipython().run_line_magic('audit', '')",
        "y = 3",
    ]

    script = session_script(cells)

    assert "%" not in script and "!" not in script and "?" not in script
    assert "get_ipython" not in script
    assert "import numpy as np" in script and "x = 2" in script and "y = 3" in script


def test_an_empty_session_produces_an_empty_script() -> None:
    assert session_script(["%audit", "   "]).strip() == ""


def test_options_are_parsed_and_unknown_ones_are_rejected() -> None:
    assert _parse("--docker my nb.ipynb".replace("my nb", "nb")) == ("nb.ipynb", True)
    assert _parse("") == (None, False)
    with pytest.raises(ValueError, match="unknown option"):
        _parse("--shell")


def test_the_magic_audits_the_cells_that_were_run_in_the_session() -> None:
    nb = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks" / "clean.ipynb"
    import json

    cells = [
        "".join(c["source"])
        for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
        if c["cell_type"] == "code"
    ]

    class Shell:
        user_ns = {"In": ["", *cells, "%audit"]}

    shown = audit_magic(Shell(), "")

    assert "TRUSTWORTHY" in shown.data
