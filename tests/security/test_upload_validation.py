"""Upload content validation.

`test_upload_validation.py` from the threat model's named suite (§89-§93):
magic bytes, extension allow-list, pickle rejection, traversal-shaped
filenames.
"""

import pytest

from app.domain.errors import InvalidInputError
from app.security.upload_validation import validate_extension, validate_head

pytestmark = pytest.mark.security

VALID_CSV = b"customer_id,churn\n1,0\n2,1\n"


def test_csv_extension_is_accepted():
    assert validate_extension("customer_churn.csv") == ".csv"


def test_extension_check_is_case_insensitive():
    assert validate_extension("CUSTOMER_CHURN.CSV") == ".csv"


@pytest.mark.parametrize(
    "filename",
    [
        "model.pkl",
        "archive.zip",
        "data.csv.gz",  # compressed uploads are out of scope in V1
        "script.py",
        "noextension",
        "",
        None,
    ],
)
def test_disallowed_extensions_are_rejected(filename):
    with pytest.raises(InvalidInputError):
        validate_extension(filename)


def test_traversal_shaped_filename_is_just_a_string(tmp_path):
    # §93: the filename never reaches a path, so the only question is whether
    # the extension check passes — and a traversal payload ending in .csv is
    # allowed *as a name*, because it is never used to build a storage key.
    assert validate_extension("../../etc/passwd.csv") == ".csv"
    # And one that isn't a CSV is rejected on the ordinary rule.
    with pytest.raises(InvalidInputError):
        validate_extension("../../etc/passwd")


def test_plain_csv_content_passes():
    validate_head(VALID_CSV)


@pytest.mark.parametrize(
    ("head", "label"),
    [
        (b"PK\x03\x04rest-of-zip", "zip"),
        (b"\x1f\x8b\x08\x00", "gzip"),
        (b"\x7fELF\x02\x01\x01", "elf"),
        (b"MZ\x90\x00\x03", "windows exe"),
        (b"%PDF-1.7", "pdf"),
        (b"\x89PNG\r\n\x1a\n", "png"),
        (b"SQLite format 3\x00", "sqlite"),
    ],
)
def test_content_type_mismatch_rejected(head, label):
    # §92: a .csv that is actually something else.
    with pytest.raises(InvalidInputError):
        validate_head(head)


@pytest.mark.parametrize("protocol", [b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"])
def test_pickle_upload_rejected(protocol):
    # §91: a pickle is arbitrary code execution to anything that loads it.
    with pytest.raises(InvalidInputError):
        validate_head(protocol + b"}q\x00.")


def test_binary_without_a_known_signature_is_still_rejected():
    # No signature to match, but a NUL byte gives it away.
    with pytest.raises(InvalidInputError):
        validate_head(b"id,name\n1,\x00\x01\x02binary")


def test_empty_file_is_rejected():
    with pytest.raises(InvalidInputError):
        validate_head(b"")
    with pytest.raises(InvalidInputError):
        validate_head(b"   \n\t  ")


def test_rejection_message_does_not_echo_file_content():
    # The head is attacker-controlled; reflecting it into an error message
    # would put arbitrary bytes into a response and a log line.
    payload = b"MZ<script>alert(1)</script>"
    with pytest.raises(InvalidInputError) as caught:
        validate_head(payload)
    assert "script" not in caught.value.message
