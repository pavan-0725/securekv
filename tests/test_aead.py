"""Tests for securekv.aead (Phase T4): confidentiality inputs and label binding."""

from __future__ import annotations

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from securekv.aead import open_, seal

K2 = bytes(range(32))
K2_OTHER = bytes(range(1, 33))
LABEL = b"\x11" * 32
OTHER_LABEL = b"\x22" * 32
V = b"kv-block" * 8  # 64 bytes, the default dummy value size (D6)


def _flip(b: bytes, i: int) -> bytes:
    return b[:i] + bytes([b[i] ^ 0x01]) + b[i + 1:]


def test_round_trip():
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2, LABEL, nonce, ct) == V


def test_ciphertext_is_value_plus_16_byte_tag():
    # D12: the server logs len(ct) = |v| + 16
    for n in (0, 1, 64, 1000):
        _, ct = seal(K2, LABEL, bytes(n))
        assert len(ct) == n + 16


def test_ciphertext_does_not_contain_the_plaintext():
    _, ct = seal(K2, LABEL, V)
    assert V not in ct


def test_opening_under_a_different_label_fails():
    # Theorem 4: AD = label binds the value to its entry. This is the binding
    # LMCache's tier lacks (Proposition 7, item 2).
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2, OTHER_LABEL, nonce, ct) is None


def test_without_label_binding_a_moved_ciphertext_is_accepted():
    # Contrast, Proposition 7: with empty AD (LMCache's choice), nothing ties the
    # ciphertext to its label, so the substitution above would succeed
    nonce = bytes(12)
    ct = AESGCM(K2).encrypt(nonce, V, None)
    assert AESGCM(K2).decrypt(nonce, ct, None) == V  # accepted under any name


@pytest.mark.parametrize("i", [0, 30, 63, 64, 79])  # body bytes and tag bytes
def test_flipped_ciphertext_bit_is_rejected(i):
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2, LABEL, nonce, _flip(ct, i)) is None


def test_flipped_nonce_bit_is_rejected():
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2, LABEL, _flip(nonce, 0), ct) is None


def test_truncated_ciphertext_is_rejected():
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2, LABEL, nonce, ct[:-1]) is None
    assert open_(K2, LABEL, nonce, b"") is None


def test_wrong_key_is_rejected():
    nonce, ct = seal(K2, LABEL, V)
    assert open_(K2_OTHER, LABEL, nonce, ct) is None


def test_nonces_are_fresh():
    # the q_o^2 / 2^(nu+1) term of Theorem 3 assumes fresh random nonces
    nonces = {seal(K2, LABEL, V)[0] for _ in range(1000)}
    assert len(nonces) == 1000
    assert all(len(n) == 12 for n in nonces)


def test_same_value_sealed_twice_gives_different_ciphertexts():
    # the server must not learn that two Puts carry equal values
    assert seal(K2, LABEL, V)[1] != seal(K2, LABEL, V)[1]


def test_empty_value_works():
    nonce, ct = seal(K2, LABEL, b"")
    assert open_(K2, LABEL, nonce, ct) == b""
    assert open_(K2, OTHER_LABEL, nonce, ct) is None


@pytest.mark.parametrize("k2", [b"", bytes(16), bytes(31), bytes(33), "k" * 32])
def test_wrong_key_length_raises(k2):
    with pytest.raises(ValueError, match="K2"):
        seal(k2, LABEL, V)
    with pytest.raises(ValueError, match="K2"):
        open_(k2, LABEL, bytes(12), bytes(16))


@pytest.mark.parametrize("nonce", [b"", bytes(8), bytes(16), "n" * 12])
def test_wrong_nonce_length_raises(nonce):
    with pytest.raises(ValueError, match="nonce"):
        open_(K2, LABEL, nonce, bytes(16))


def test_non_bytes_inputs_raise():
    with pytest.raises(ValueError, match="label"):
        seal(K2, "label", V)
    with pytest.raises(ValueError, match="v must"):
        seal(K2, LABEL, bytearray(V))
    with pytest.raises(ValueError, match="ct"):
        open_(K2, LABEL, bytes(12), "ct")
