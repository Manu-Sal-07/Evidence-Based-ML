"""Fixtures shared by the integration tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _sandbox_readable_tmp_path(request: pytest.FixtureRequest) -> None:
    """Open each test's tmp_path to the sandbox user.

    pytest creates tmp_path with mode 0700, and the trace and analysis containers run as uid
    65534, so on a Linux host every folder mounted from tmp_path was unreadable inside them.
    Docker Desktop does not enforce host modes, so this only ever failed in CI.
    """
    if "tmp_path" in request.fixturenames:
        request.getfixturevalue("tmp_path").chmod(0o755)
