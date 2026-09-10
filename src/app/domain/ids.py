"""UUIDv7 identifiers (RFC 9562 §5.7).

`data-model.md` §1.1 chose v7 over v4 and bigserial: unguessable like v4, but
time-ordered, so inserts append to the right-hand edge of the B-tree instead
of scattering across it. Random v4 keys cause page splits, WAL bloat and a
cold buffer cache; sequential integers leak volume and invite enumeration.

Generated application-side rather than by a database default, because the ID
is needed *before* the INSERT: storage URIs embed a dataset_id, and children
are inserted alongside their parent in one transaction without a RETURNING
round-trip. Postgres 16 has no built-in `uuidv7()` either (that arrives in 18).

Layout, most significant bit first:

    48 bits  unix timestamp in milliseconds
     4 bits  version (0111)
    12 bits  rand_a
     2 bits  variant (10)
    62 bits  rand_b
"""

from __future__ import annotations

import os
import time
from uuid import UUID

_VERSION = 0x7
_VARIANT = 0b10


def new_id() -> UUID:
    """A fresh UUIDv7.

    IDs generated within the same millisecond are ordered randomly relative
    to each other: this deliberately omits the optional monotonic counter
    from RFC 9562 §6.2. Insert locality survives that — ordering holds at
    millisecond granularity, which is what keeps the index append-only — and
    the counter only starts to matter at insert rates far above anything
    this system will see.
    """
    timestamp_ms = time.time_ns() // 1_000_000
    random_bits = int.from_bytes(os.urandom(10), "big")

    rand_a = (random_bits >> 62) & 0xFFF
    rand_b = random_bits & ((1 << 62) - 1)

    value = (timestamp_ms << 80) | (_VERSION << 76) | (rand_a << 64) | (_VARIANT << 62) | rand_b
    return UUID(int=value)
