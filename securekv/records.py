"""Record files (Sections 4.2 and 4.5).

Each record is stored as records/<hex(id)>.bin and encrypted with AES-256-GCM
under K_E, using a random 12-byte nonce and the record identifier as associated
data. The plaintext is

    type byte (0 = real, 1 = dummy) || SHA-256(enc(p)) || enc(b) || v
"""

import hashlib
import os
from typing import Optional, Sequence, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .encoding import dec_tokens, enc_tokens

REAL = 0
DUMMY = 1
NONCE_LEN = 12


def plaintext_len(block_len: int, kv_len: int) -> int:
    return 1 + 32 + 4 + 4 * block_len + kv_len


def seal(KE: bytes, rid: bytes, p: bytes, block: Sequence[int], kv: bytes,
         kind: int = REAL) -> bytes:
    pt = bytes([kind]) + hashlib.sha256(p).digest() + enc_tokens(block) + kv
    nonce = os.urandom(NONCE_LEN)
    return nonce + AESGCM(KE).encrypt(nonce, pt, rid)


def open_record(KE: bytes, rid: bytes, blob: bytes,
                p: bytes) -> Optional[Tuple[int, list, bytes]]:
    """Authenticate and decrypt a record and check its context.

    Returns (kind, block, kv), or None if the record fails authentication
    (modified, or stored under a different identifier) or belongs to a
    different context.
    """
    try:
        pt = AESGCM(KE).decrypt(blob[:NONCE_LEN], blob[NONCE_LEN:], rid)
    except InvalidTag:
        return None
    kind = pt[0]
    if pt[1:33] != hashlib.sha256(p).digest():
        return None
    block, off = dec_tokens(pt, 33)
    return kind, block, pt[off:]


def dummy(KE: bytes, rid: bytes, p: bytes, block_len: int, kv_len: int) -> bytes:
    """A dummy record with the same length as a real record."""
    return seal(KE, rid, p, [0] * block_len, os.urandom(kv_len), kind=DUMMY)
