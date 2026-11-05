"""Value encryption: AES-256-GCM with the label as associated data (Phase T4).

Implements: the Put/Get value handling of Proposal §5: fresh nonce N,
ciphertext AE.Enc_K2(N, v, AD = t), and decryption that fails on any record not
sealed under this exact label. Confidentiality feeds Theorem 3 (IND$-CPA term);
the label-as-AD binding is what Theorem 4 (integrity) and Corollary 5 (domain
isolation) rest on.
Role: the client (T6) seals values before server.put and opens what
server.get returns; failure is reported as None, which the protocol treats
as a cache miss.
Public API: seal, open_.
Decisions applied: D12, D13.
"""

from __future__ import annotations

import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from securekv.params import KEY_BYTES, NONCE_BYTES


def _check_bytes(name: str, x: object, length: int | None = None) -> None:
    """Raise ValueError unless `x` is bytes (of exactly `length`, if given)."""
    if not isinstance(x, bytes):
        raise ValueError(f"{name} must be bytes, got {type(x).__name__}")
    if length is not None and len(x) != length:
        raise ValueError(f"{name} must be {length} bytes, got {len(x)}")


def seal(k2: bytes, label: bytes, v: bytes) -> tuple[bytes, bytes]:
    """Encrypt and authenticate a KV value under its label (Proposal §5, Put).

    Args:
        k2: the value key K2, 32 bytes (D13).
        label: the label token t the value is stored under.
        v: the KV value (dummy bytes in simulation, D6).

    Returns:
        (nonce, ct): a fresh 12-byte nonce and the ciphertext with its 16-byte
        tag appended, so len(ct) == len(v) + 16 (the size the server logs, D12).

    Raises:
        ValueError: if k2 is not 32 bytes or label / v is not bytes.
    """
    _check_bytes("K2", k2, KEY_BYTES)
    _check_bytes("label", label)
    _check_bytes("v", v)
    # SECURITY: a fresh random 96-bit nonce per Put; a repeat under K2 breaks
    # GCM, which is the q_o^2 / 2^(nu+1) term of Theorems 3 and 4
    nonce = os.urandom(NONCE_BYTES)
    # SECURITY: AD = label binds the value to its entry (Theorem 4). With empty
    # AD, as in LMCache's tier, a ciphertext moved to another label still
    # decrypts (Proposition 7, item 2)
    ct = AESGCM(k2).encrypt(nonce, v, label)
    return nonce, ct


def open_(k2: bytes, label: bytes, nonce: bytes, ct: bytes) -> bytes | None:
    """Decrypt and verify a record fetched for `label` (Proposal §5, Get).

    Named open_ to avoid shadowing the built-in open.

    Args:
        k2: the value key K2, 32 bytes.
        label: the label token t the client asked for.
        nonce: the 12-byte nonce returned by the server.
        ct: the ciphertext with tag returned by the server.

    Returns:
        The value v, or None if verification fails: wrong label, wrong key, or
        any modified bit of nonce or ciphertext. The caller treats None as a
        miss (Proposal §5: "the lookup is treated as unsuccessful").

    Raises:
        ValueError: if k2 is not 32 bytes, nonce is not 12 bytes, or label / ct
            is not bytes. These are client bugs, not server misbehaviour.
    """
    _check_bytes("K2", k2, KEY_BYTES)
    _check_bytes("nonce", nonce, NONCE_BYTES)
    _check_bytes("label", label)
    _check_bytes("ct", ct)
    try:
        return AESGCM(k2).decrypt(nonce, ct, label)
    except InvalidTag:
        # SECURITY: a failed check must look exactly like a miss to the caller,
        # never like a value; the server may return arbitrary records (§4.1)
        return None
