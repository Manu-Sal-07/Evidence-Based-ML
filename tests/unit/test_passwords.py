from app.security.passwords import (
    hash_password,
    needs_rehash,
    verify_dummy_password,
    verify_password,
)


def test_hash_is_argon2id_and_not_the_plaintext():
    hashed = hash_password("correct horse battery staple")
    assert hashed.startswith("$argon2id$")
    assert "correct horse battery staple" not in hashed


def test_same_password_hashes_differently_each_time():
    # Per-password random salt: identical passwords must not produce
    # identical hashes, or a dump reveals which accounts share one.
    assert hash_password("same-password") != hash_password("same-password")


def test_correct_password_verifies():
    assert verify_password("s3cret", hash_password("s3cret")) is True


def test_wrong_password_does_not_verify():
    assert verify_password("wrong", hash_password("s3cret")) is False


def test_corrupt_hash_returns_false_rather_than_raising():
    # Must be indistinguishable from a wrong password to the caller, not a 500.
    assert verify_password("s3cret", "not-a-real-hash") is False
    assert verify_password("s3cret", "") is False


def test_dummy_verification_does_not_raise():
    # Called on the no-such-user path purely to burn equivalent time.
    verify_dummy_password()


def test_current_parameters_do_not_need_rehash():
    assert needs_rehash(hash_password("s3cret")) is False


def test_unparseable_hash_is_treated_as_needing_rehash():
    assert needs_rehash("garbage") is True
