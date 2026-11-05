"""Cache labels: the keyed hash chain and its unkeyed counterpart (Phase T3).

Implements: label derivation of Proposal §5,
    t_0 = F_K1(<0, d, mu>),  t_j = F_K1(<1, t_{j-1}, z[(j-1)B+1 .. jB]>),
with F = HMAC-SHA256 (Lemma 2), and the public-hash variant F = SHA-256 used to
show that unkeyed labels are not L-secure (Theorem 6).
Role: the client (T6) calls chain() to turn a request's tokens into the label
tokens t_1..t_m that the server sees; nothing here touches values or the server.
Public API: encode, pack_tokens, LabelScheme, KeyedChain, UnkeyedChain,
make_label_scheme.
Decisions applied: D2, D4, D13, D14.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from securekv.params import KEY_BYTES, TOKEN_BYTES

# Tags of the encoding <.>: they keep the start input <0, d, mu> and the step
# input <1, t_prev, block> in disjoint parts of the PRF's domain (Lemma 2).
_TAG_START = 0
_TAG_STEP = 1

_MAX_TOKEN = 2**32  # tokens are packed as uint32 (D14)
_MAX_FIELD = 2**32  # field lengths are packed as uint32 (D14)


# --- unambiguous encoding <.> (Proposal §5, decisions D14) ---


def encode(tag: int, *fields: bytes) -> bytes:
    """Encode a tag and fields as one string that can be parsed back uniquely.

    Layout: one tag byte, then for each field its length as 4-byte big-endian
    followed by its bytes. Length prefixes make the split between fields
    explicit, so <1, b"ab", b"c"> and <1, b"a", b"bc"> differ (D14).

    Args:
        tag: domain-separation tag in 0..255.
        fields: byte strings, each shorter than 2**32 bytes.

    Returns:
        The encoded bytes.

    Raises:
        ValueError: if tag is not an int in 0..255, a field is not bytes, or a
            field is too long for its 4-byte length prefix.
    """
    if isinstance(tag, bool) or not isinstance(tag, int) or not 0 <= tag <= 255:
        raise ValueError(f"tag must be an int in 0..255, got {tag!r}")
    parts = [bytes([tag])]
    for i, f in enumerate(fields):
        if not isinstance(f, bytes):
            raise ValueError(f"field {i} must be bytes, got {type(f).__name__}")
        if len(f) >= _MAX_FIELD:
            raise ValueError(f"field {i} is too long ({len(f)} bytes)")
        parts.append(len(f).to_bytes(4, "big"))
        parts.append(f)
    return b"".join(parts)


def _check_token(tok: object) -> None:
    """Raise ValueError unless `tok` is an int in [0, 2**32)."""
    if isinstance(tok, bool) or not isinstance(tok, int) or not 0 <= tok < _MAX_TOKEN:
        raise ValueError(f"token must be an int in [0, 2**32), got {tok!r}")


def pack_tokens(block: Sequence[int]) -> bytes:
    """Pack a block of token ids as big-endian uint32, 4 bytes per token (D14).

    Args:
        block: token ids z[(j-1)B+1 .. jB].

    Returns:
        4 * len(block) bytes.

    Raises:
        ValueError: if a token is not an int in [0, 2**32).
    """
    for tok in block:
        _check_token(tok)
    return struct.pack(f">{len(block)}I", *block)


# --- the interface the client uses ---


@runtime_checkable
class LabelScheme(Protocol):
    """A way of deriving label tokens t_j from (d, mu, z) (Proposal §5)."""

    def start(self, d: str, mu: str) -> bytes:
        """Return t_0 for tenant domain `d` and model id `mu`."""
        ...

    def step(self, t_prev: bytes, block: Sequence[int]) -> bytes:
        """Return t_j from t_{j-1} and the B tokens of block j."""
        ...

    def chain(self, d: str, mu: str, tokens: Sequence[int], B: int) -> list[bytes]:
        """Return [t_1, ..., t_m] for the full blocks of `tokens`."""
        ...


class _HashChain:
    """Shared chain logic; subclasses supply the function F via _f()."""

    def _f(self, msg: bytes) -> bytes:  # pragma: no cover - overridden
        raise NotImplementedError

    def start(self, d: str, mu: str) -> bytes:
        """t_0 = F(<0, d, mu>) (Proposal §5).

        Args:
            d: tenant domain.
            mu: model identifier (D2).

        Returns:
            The 32-byte token t_0.

        Raises:
            ValueError: if d or mu is not a str.
        """
        if not isinstance(d, str) or not isinstance(mu, str):
            raise ValueError(f"d and mu must be str, got {d!r}, {mu!r}")
        # d and mu are inside every label through t_0: this is what separates
        # tenants (Corollary 5) and model versions (rollback remark, §7.3)
        return self._f(encode(_TAG_START, d.encode("utf-8"), mu.encode("utf-8")))

    def step(self, t_prev: bytes, block: Sequence[int]) -> bytes:
        """t_j = F(<1, t_{j-1}, block_j>) (Proposal §5).

        Args:
            t_prev: the previous token t_{j-1} (32 bytes).
            block: the tokens of block j.

        Returns:
            The 32-byte token t_j.

        Raises:
            ValueError: if t_prev is not 32 bytes or a token is out of range.
        """
        if not isinstance(t_prev, bytes) or len(t_prev) != TOKEN_BYTES:
            raise ValueError(f"t_prev must be {TOKEN_BYTES} bytes, got {t_prev!r}")
        # chaining through t_prev makes t_j depend on the whole prefix z[1..jB],
        # i.e. on the label l_j(d, z) of Proposal §4.2, with one F call per block
        return self._f(encode(_TAG_STEP, t_prev, pack_tokens(block)))

    def chain(self, d: str, mu: str, tokens: Sequence[int], B: int) -> list[bytes]:
        """Label tokens t_1..t_m for the full blocks of `tokens` (Proposal §5).

        Args:
            d: tenant domain.
            mu: model identifier.
            tokens: the token sequence z.
            B: tokens per block.

        Returns:
            [t_1, ..., t_m] with m = len(tokens) // B. t_0 is not included and a
            trailing partial block is ignored (decisions D4).

        Raises:
            ValueError: if B is not a positive int or any token, including one
                in the ignored partial block, is outside [0, 2**32).
        """
        if isinstance(B, bool) or not isinstance(B, int) or B <= 0:
            raise ValueError(f"B must be a positive int, got {B!r}")
        m = len(tokens) // B
        # OURS (D4): the partial block is never labelled, but a bad token there
        # is still a caller bug, so validate it rather than drop it silently
        for tok in tokens[m * B:]:
            _check_token(tok)
        t = self.start(d, mu)
        labels: list[bytes] = []
        for j in range(m):
            # Step j+1: extend the chain by one block (incremental, one F call)
            t = self.step(t, tokens[j * B:(j + 1) * B])
            labels.append(t)
        return labels


# --- the two schemes ---


class KeyedChain(_HashChain):
    """SecureKV labels: F = HMAC-SHA256 under the secret key K1 (Lemma 2)."""

    def __init__(self, k1: bytes) -> None:
        """Create the chain.

        Args:
            k1: the label key K1, exactly 32 bytes (D13).

        Raises:
            ValueError: if k1 is not 32 bytes.
        """
        if not isinstance(k1, bytes) or len(k1) != KEY_BYTES:
            raise ValueError(
                f"K1 must be {KEY_BYTES} bytes, got "
                f"{len(k1) if isinstance(k1, bytes) else type(k1).__name__}"
            )
        self._k1 = k1

    def _f(self, msg: bytes) -> bytes:
        # SECURITY: K1 is what stops the server recomputing labels for guessed
        # prefixes; without it this is UnkeyedChain and Theorem 6 applies
        return hmac.new(self._k1, msg, hashlib.sha256).digest()

    def __repr__(self) -> str:
        # SECURITY: never print K1
        return "KeyedChain(k1=<redacted>)"


class UnkeyedChain(_HashChain):
    """Public labels: F = SHA-256, no key; anyone can compute them (Theorem 6).

    This models the unkeyed prefix hashing of current engines (Proposal §7.4,
    §9.1). It exists only to demonstrate offline prompt confirmation.
    """

    def _f(self, msg: bytes) -> bytes:
        # SECURITY: no secret input, so labels are publicly computable
        return hashlib.sha256(msg).digest()

    def __repr__(self) -> str:
        return "UnkeyedChain()"


def make_label_scheme(name: Literal["keyed", "unkeyed"], k1: bytes | None) -> LabelScheme:
    """Build the label scheme named in RunConfig.label_scheme.

    Args:
        name: "keyed" (SecureKV) or "unkeyed" (Theorem 6 variant).
        k1: the label key K1; required for "keyed", ignored for "unkeyed"
            (an unkeyed scheme has no key to use).

    Returns:
        A KeyedChain or UnkeyedChain.

    Raises:
        ValueError: on an unknown name, or "keyed" without a valid 32-byte k1.
    """
    if name == "keyed":
        if k1 is None:
            raise ValueError("the keyed scheme needs K1")
        return KeyedChain(k1)
    if name == "unkeyed":
        return UnkeyedChain()
    raise ValueError(f"label scheme must be 'keyed' or 'unkeyed', got {name!r}")
