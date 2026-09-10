import time
from uuid import UUID

from app.domain.ids import new_id


def test_is_a_version_7_uuid():
    assert new_id().version == 7


def test_variant_is_rfc_4122():
    # The two variant bits must be 0b10. Getting these wrong produces a UUID
    # that other tooling refuses to parse as v7.
    assert new_id().variant == "specified in RFC 4122"


def test_ids_are_unique():
    assert len({new_id() for _ in range(10_000)}) == 10_000


def test_ids_are_time_ordered_across_milliseconds():
    # The property the whole choice of v7 exists for: later IDs sort higher,
    # so inserts append to the right-hand edge of the index.
    earlier = new_id()
    time.sleep(0.005)
    later = new_id()
    assert earlier.int < later.int


def test_timestamp_matches_wall_clock():
    before_ms = time.time_ns() // 1_000_000
    generated = new_id()
    after_ms = time.time_ns() // 1_000_000

    embedded_ms = generated.int >> 80
    assert before_ms <= embedded_ms <= after_ms


def test_round_trips_through_string_form():
    generated = new_id()
    assert UUID(str(generated)) == generated
