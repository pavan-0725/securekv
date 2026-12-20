"""The Pi_bas construction of Cash et al. (NDSS 2014, Figure 2), as instantiated
in Sections 4.3 and 4.5 of the proposal.

  F        = HMAC-SHA-256
  K1       = HMAC_K(0x01 || enc(p))
  K2       = HMAC_K(0x02 || enc(p))
  label(c) = HMAC_K1(c)                     (c as 8-byte big-endian)
  entry    = label (32 B) || IV (16 B) || AES-256-CTR_K2(id) (16 B)  = 64 bytes

Setup builds the sorted index gamma; Search walks c = 0, 1, ... until a lookup
returns bottom and decrypts the identifiers found.
"""

import hashlib
import hmac
import os
from typing import Dict, List, Tuple

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .encoding import enc_counter

LABEL_LEN = 32
IV_LEN = 16
ID_LEN = 16
ENTRY_LEN = LABEL_LEN + IV_LEN + ID_LEN  # 64 bytes


def F(key: bytes, msg: bytes) -> bytes:
    """The PRF: HMAC-SHA-256."""
    return hmac.new(key, msg, hashlib.sha256).digest()


def derive_keys(K: bytes, p: bytes) -> Tuple[bytes, bytes]:
    """K1 = F(K, 1 || p), K2 = F(K, 2 || p)."""
    return F(K, b"\x01" + p), F(K, b"\x02" + p)


def label(K1: bytes, c: int) -> bytes:
    return F(K1, enc_counter(c))


def _ctr(K2: bytes, iv: bytes, data: bytes) -> bytes:
    # CTR encryption and decryption are the same operation.
    c = Cipher(algorithms.AES(K2), modes.CTR(iv)).encryptor()
    return c.update(data) + c.finalize()


def enc_id(K2: bytes, rid: bytes) -> bytes:
    """Enc_K2(id) with AES-256-CTR and a fresh random 16-byte IV."""
    iv = os.urandom(IV_LEN)
    return iv + _ctr(K2, iv, rid)


def dec_id(K2: bytes, blob: bytes) -> bytes:
    return _ctr(K2, blob[:IV_LEN], blob[IV_LEN:])


def setup(K: bytes, DB: Dict[bytes, List[bytes]]) -> bytes:
    """Pi_bas.Setup. DB maps enc(p) -> list of 16-byte record identifiers.

    Returns the encrypted index gamma, serialized as sorted 64-byte entries.
    """
    entries = []
    for p, ids in DB.items():
        K1, K2 = derive_keys(K, p)
        for c, rid in enumerate(ids):
            assert len(rid) == ID_LEN
            entries.append(label(K1, c) + enc_id(K2, rid))
    entries.sort()  # sort by label (Fig. 2: L is sorted before Create)
    return b"".join(entries)


def token(K: bytes, p: bytes) -> Tuple[bytes, bytes]:
    """Client side of Search: the search token (K1, K2) for context p."""
    return derive_keys(K, p)


def load_index(gamma: bytes) -> Dict[bytes, bytes]:
    """Server side: the dictionary built from the sorted index."""
    assert len(gamma) % ENTRY_LEN == 0
    return {
        gamma[i:i + LABEL_LEN]: gamma[i + LABEL_LEN:i + ENTRY_LEN]
        for i in range(0, len(gamma), ENTRY_LEN)
    }


def search(index: Dict[bytes, bytes], K1: bytes, K2: bytes) -> List[bytes]:
    """Server side of Search: look up F(K1, c) for c = 0, 1, ... until bottom."""
    ids = []
    c = 0
    while True:
        entry = index.get(label(K1, c))
        if entry is None:
            return ids
        ids.append(dec_id(K2, entry))
        c += 1
