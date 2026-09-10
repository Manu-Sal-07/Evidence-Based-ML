"""Enforces the layering rules in CLAUDE.md §6 (domain/application purity).

A dependency rule that isn't tested is a comment — see pyproject.toml
[tool.importlinter] for the contracts this asserts against. `lint_imports`
is import-linter's own public entry point (same one its CLI calls) —
it handles contract-type registration, prints a human-readable report on
failure, and returns a plain bool, so we don't need to reach into its
internal Report object.
"""

from importlinter import configuration
from importlinter.application.use_cases import lint_imports

# The CLI entry point triggers this as an import-time side effect (see
# importlinter.cli). We call the library directly instead of shelling out,
# so it has to be done explicitly here.
configuration.configure()


def test_import_contracts_pass() -> None:
    passed = lint_imports(config_filename="pyproject.toml", no_logo=True, is_debug_mode=True)
    assert passed, "import-linter contract(s) violated — see output above"
