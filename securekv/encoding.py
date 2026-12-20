"""Encodings from Section 4.5 of the proposal.

Each value is a 4-byte big-endian length followed by its bytes. Token IDs are
4-byte integers and counters are 8-byte big-endian integers.
"""

import struct
from typing import Sequence


def enc(x: bytes) -> bytes:
    """4-byte big-endian length followed by the bytes."""
    return struct.pack(">I", len(x)) + x


def enc_tokens(tokens: Sequence[int]) -> bytes:
    """A block of token IDs, each as a 4-byte integer, length-prefixed."""
    return enc(b"".join(struct.pack(">I", t) for t in tokens))


def dec_tokens(buf: bytes, offset: int = 0):
    """Inverse of enc_tokens. Returns (tokens, next_offset)."""
    (n,) = struct.unpack(">I", buf[offset:offset + 4])
    body = buf[offset + 4:offset + 4 + n]
    tokens = [struct.unpack(">I", body[i:i + 4])[0] for i in range(0, n, 4)]
    return tokens, offset + 4 + n


def enc_context(d: str, mu: str, prefix_tokens: Sequence[int]) -> bytes:
    """enc(p) for p_j = (d, mu, b_1, ..., b_j)  (Section 4.1, eq. 2).

    With no preceding tokens this is the initial context p_0 = (d, mu).
    """
    return enc(d.encode()) + enc(mu.encode()) + enc_tokens(prefix_tokens)


def enc_counter(c: int) -> bytes:
    """Counter c as an 8-byte big-endian integer."""
    return struct.pack(">Q", c)
