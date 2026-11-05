"""The trusted client: label derivation plus sealed Put/Get (Phase T6).

Implements: the dictionary operations of Proposal §5. Put seals v under the
label token t (AD = t) with a fresh nonce and sends (t, N, ct). Get fetches the record for t and decrypts with AD = t; a
missing record or a failed check is an unsuccessful lookup.
Role: holds K1 (inside the label scheme) and K2; the access protocol (T7) calls
labels() once per request and then get()/put() per block. Everything the
server learns passes through store.Server, which logs it.
Public API: Client.
Decisions applied: D6, D13.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from securekv.aead import open_, seal
from securekv.labels import LabelScheme, make_label_scheme
from securekv.params import KEY_BYTES, NONCE_BYTES
from securekv.store import Server


class Client:
    """The serving process inside the trust boundary (Proposal §4.1).

    Attributes:
        scheme: the label scheme (keyed: holds K1).
        server: the untrusted server records go to and come from.
    """

    def __init__(self, scheme: LabelScheme, k2: bytes, server: Server) -> None:
        """Create a client from an existing scheme, value key and server.

        Args:
            scheme: a KeyedChain or UnkeyedChain.
            k2: the value key K2, 32 bytes (D13).
            server: the storage server.

        Raises:
            ValueError: if scheme is not a LabelScheme or k2 is not 32 bytes.
        """
        if not isinstance(scheme, LabelScheme):
            raise ValueError(f"scheme must be a LabelScheme, got {type(scheme).__name__}")
        if not isinstance(k2, bytes) or len(k2) != KEY_BYTES:
            raise ValueError(f"K2 must be {KEY_BYTES} bytes")
        self.scheme = scheme
        self.server = server
        self._k2 = k2

    @classmethod
    def create(
        cls,
        label_scheme: str,
        server: Server,
        k1: bytes | None = None,
        k2: bytes | None = None,
    ) -> Client:
        """Build a client from RunConfig.label_scheme, drawing missing keys.

        Args:
            label_scheme: "keyed" or "unkeyed".
            server: the storage server.
            k1: the label key K1; fresh random if None (ignored when unkeyed).
            k2: the value key K2; fresh random if None.

        Returns:
            A ready Client.

        Raises:
            ValueError: on an unknown scheme name or a key of the wrong length.
        """
        # SECURITY: keys come from the OS CSPRNG; a fixed or guessable K1 turns
        # the keyed chain back into a public hash (Theorem 6)
        k1 = os.urandom(KEY_BYTES) if k1 is None else k1
        k2 = os.urandom(KEY_BYTES) if k2 is None else k2
        return cls(make_label_scheme(label_scheme, k1), k2, server)

    def labels(self, d: str, mu: str, tokens: Sequence[int], B: int) -> list[bytes]:
        """Label tokens t_1..t_m of `tokens` in domain `d` for model `mu`.

        See LabelScheme.chain: m = len(tokens) // B, partial block ignored (D4).
        """
        return self.scheme.chain(d, mu, tokens, B)

    def put(self, token: bytes, v: bytes, t: float) -> None:
        """Put(t, v): seal v under its label and hand the record to the server.

        Args:
            token: the label token t_j.
            v: the KV value (dummy bytes in simulation, D6).
            t: simulated time of the operation.
        """
        # Step 1: fresh nonce, encrypt with AD = label (Proposal §5, Put)
        nonce, ct = seal(self._k2, token, v)
        # Step 2: the server stores (t, N, ct) and logs (put, opeq, |ct|)
        self.server.put(token, nonce, ct, t)

    def get(self, token: bytes, t: float) -> bytes | None:
        """Get(t): fetch the record for `token` and verify it.

        Args:
            token: the label token t_j.
            t: simulated time of the operation.

        Returns:
            The value, or None if the server has no record or the record does
            not verify under this label and K2 (Proposal §5, Get).
        """
        # Step 1: the server looks up t and logs (get, opeq, found)
        rec = self.server.get(token, t)
        if rec is None:
            return None
        # SECURITY: a malicious server may return anything (§4.1); a record
        # that is not even well-formed is a failed lookup, not a client crash
        if (
            not isinstance(rec, tuple)
            or len(rec) != 2
            or not all(isinstance(x, bytes) for x in rec)
            or len(rec[0]) != NONCE_BYTES
        ):
            return None
        nonce, ct = rec
        # Step 2: decrypt with AD = label; a record moved from any other label,
        # domain or key fails here (Theorem 4, Corollary 5)
        return open_(self._k2, token, nonce, ct)

    def __repr__(self) -> str:
        # SECURITY: never print K2 (or K1, which the scheme's repr redacts)
        return f"Client(scheme={self.scheme!r}, k2=<redacted>)"
