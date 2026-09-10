"""Content checks for uploaded datasets.

Implements the upload row of `docs/security/threat-model.md` (§89-§93). Pure
functions over bytes — no I/O, no framework — so every rule here is directly
testable and the threat model maps one-to-one onto tests.

The awkward truth about validating CSV: **it has no magic bytes.** There is
no signature to allow-list, because a CSV is just text. So the check is
inverted — deny anything that carries a *known* signature of something else,
and reject anything that doesn't look like text at all. That is weaker than
an allow-list and worth saying out loud rather than implying the check is
stronger than it is; the real structural parse happens later, inside the
sandbox (§90, week 9).
"""

from __future__ import annotations

from app.domain.errors import InvalidInputError

ALLOWED_EXTENSIONS = frozenset({".csv"})

# .gz is deliberately absent. Accepting compressed uploads opens the
# decompression-bomb vector (§89, a 40 GB expansion from a small file), whose
# mitigation is a cap enforced *during* decompression. V1 does not accept
# compressed files at all, which removes the vector rather than mitigating
# it. When .gz is added, that cap lands in the same change.

# Signatures of formats that must never arrive claiming to be a CSV. The
# pickle entries matter most: §91 — a pickle is arbitrary code execution the
# moment anything loads it.
_FORBIDDEN_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "zip archive"),
    (b"\x1f\x8b", "gzip archive"),
    (b"BZh", "bzip2 archive"),
    (b"\xfd7zXZ\x00", "xz archive"),
    (b"7z\xbc\xaf\x27\x1c", "7-zip archive"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows executable"),
    (b"\xca\xfe\xba\xbe", "Java class file"),
    (b"%PDF", "PDF document"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"\x80\x02", "Python pickle (protocol 2)"),
    (b"\x80\x03", "Python pickle (protocol 3)"),
    (b"\x80\x04", "Python pickle (protocol 4)"),
    (b"\x80\x05", "Python pickle (protocol 5)"),
    (b"SQLite format 3\x00", "SQLite database"),
)

# Enough to catch a signature and any NUL bytes near the start without
# holding a large slice in memory.
HEAD_BYTES = 8192


def validate_extension(filename: str | None) -> str:
    """Check the *claimed* extension, and never trust it for anything else.

    The filename is attacker-controlled and is used for exactly two things:
    this check, and display. It never reaches a filesystem path or a storage
    key — those are built from UUIDs (§93), which is what makes
    `../../etc/passwd` a boring string rather than a traversal.
    """
    if not filename:
        raise InvalidInputError("a filename is required")

    _, dot, extension = filename.rpartition(".")
    if not dot:
        raise InvalidInputError("file must have a .csv extension")

    normalised = f".{extension.lower()}"
    if normalised not in ALLOWED_EXTENSIONS:
        raise InvalidInputError("file must have a .csv extension")
    return normalised


def validate_head(head: bytes) -> None:
    """Reject content that is demonstrably not a text CSV.

    Runs on the first chunk, before the rest of the body is streamed
    anywhere — so a rejected upload costs one chunk, not 100 MB.
    """
    for signature, description in _FORBIDDEN_SIGNATURES:
        if head.startswith(signature):
            raise InvalidInputError(
                f"file content looks like a {description}, not a CSV",
                details={"declared": "csv"},
            )

    # A NUL byte is the cheapest reliable "this is binary" signal, and it
    # catches formats with no signature at all — including a pickle whose
    # opcode stream happens to start with printable characters.
    if b"\x00" in head:
        raise InvalidInputError("file content is binary, not a CSV")

    if not head.strip():
        raise InvalidInputError("file is empty")
