"""What the parent does with a container's output: it is hostile input.
No Docker needed."""

from __future__ import annotations

from pathlib import Path

from app.audit.trace.docker_runner import MAX_RESULT_BYTES, DockerTraceRunner


def _read(tmp_path: Path, content: str | bytes) -> object:
    path = tmp_path / "result.json"
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return DockerTraceRunner._read_result(path)


def test_a_well_formed_result_is_accepted(tmp_path: Path) -> None:
    result = _read(tmp_path, '{"ok": true, "timed_out": false, "error": null, "stdout": "hi"}')
    assert result.ok and result.stdout == "hi"  # type: ignore[attr-defined]


def test_extra_fields_are_rejected_not_ignored(tmp_path: Path) -> None:
    result = _read(
        tmp_path, '{"ok": true, "timed_out": false, "error": null, "stdout": "", "cmd": "rm -rf"}'
    )
    assert not result.ok and "no valid result" in result.error  # type: ignore[attr-defined]


def test_wrong_types_are_rejected_not_coerced(tmp_path: Path) -> None:
    result = _read(tmp_path, '{"ok": "yes", "timed_out": 0, "error": null, "stdout": ""}')
    assert not result.ok  # type: ignore[attr-defined]


def test_garbage_and_missing_files_become_a_failed_result(tmp_path: Path) -> None:
    assert not _read(tmp_path, "not json").ok  # type: ignore[attr-defined]
    assert not DockerTraceRunner._read_result(tmp_path / "absent.json").ok


def test_an_oversized_result_is_refused_unread(tmp_path: Path) -> None:
    result = _read(tmp_path, b" " * (MAX_RESULT_BYTES + 1))
    assert not result.ok  # type: ignore[attr-defined]
