import json
import logging

from app.infrastructure.logging import (
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    get_logger,
    new_correlation_id,
)


def _last_json_line(captured: str) -> dict:
    return json.loads(captured.strip().splitlines()[-1])


def test_safe_inbound_correlation_id_is_reused():
    assert new_correlation_id("abc-123_XY.z") == "abc-123_XY.z"


def test_unsafe_inbound_correlation_ids_are_replaced():
    # Newlines would let a caller forge extra log entries; an unbounded
    # value is a memory/log-volume vector.
    assert new_correlation_id("forged\nlevel=error") != "forged\nlevel=error"
    assert new_correlation_id("x" * 65) != "x" * 65
    assert new_correlation_id("has spaces") != "has spaces"
    assert new_correlation_id("") not in ("", None)
    assert len(new_correlation_id(None)) == 32


def test_json_output_carries_the_bound_correlation_id(capsys):
    configure_logging(level="INFO", log_format="json")
    bind_correlation_id("req-1")
    try:
        get_logger("test").info("hello", dataset_id="abc")
    finally:
        clear_correlation_id()

    payload = _last_json_line(capsys.readouterr().err)
    assert payload["correlation_id"] == "req-1"
    assert payload["event"] == "hello"
    assert payload["dataset_id"] == "abc"
    assert payload["level"] == "info"
    assert "timestamp" in payload


def test_correlation_id_is_gone_after_clearing(capsys):
    configure_logging(level="INFO", log_format="json")
    bind_correlation_id("req-2")
    clear_correlation_id()
    get_logger("test").info("after clear")

    assert "correlation_id" not in _last_json_line(capsys.readouterr().err)


def test_stdlib_loggers_render_through_the_same_pipeline(capsys):
    # The whole point of the ProcessorFormatter wiring: uvicorn/SQLAlchemy
    # emit via the stdlib and must still come out as JSON.
    configure_logging(level="INFO", log_format="json")
    logging.getLogger("uvicorn.error").warning("stdlib line")

    payload = _last_json_line(capsys.readouterr().err)
    assert payload["event"] == "stdlib line"
    assert payload["logger"] == "uvicorn.error"
    assert payload["level"] == "warning"


def test_level_filtering_is_applied(capsys):
    configure_logging(level="WARNING", log_format="json")
    get_logger("test").info("should not appear")

    assert capsys.readouterr().err.strip() == ""
