"""The untrusted storage server and its view log (Phase T5).

Implements: the server of Proposal §4.1 holding the encrypted dictionary EDX
(§5), and the leakage it observes per operation (§6.1): L_Put =
(put, opeq(l), |v|), L_Get = (get, opeq(l)), with order and timing. opeq is
represented by label_id, assigned on first sight of a label token (D10).
Role: the client (T6) calls put/get with label tokens and sealed records; the
server keeps the records in memory and writes one ViewEvent per call through
its ViewLogWriter. MaliciousServer adds the tampering used by the integrity
tests (Theorem 4, Corollary 5).
Public API: Server, MaliciousServer.
Decisions applied: D10, D11, D12, D15.
"""

from __future__ import annotations

import math

from securekv.viewlog import ViewEvent, ViewLogWriter


def _check_bytes(name: str, x: object) -> None:
    """Raise ValueError unless `x` is bytes."""
    if not isinstance(x, bytes):
        raise ValueError(f"{name} must be bytes, got {type(x).__name__}")


def _check_time(t: object) -> None:
    """Raise ValueError unless `t` is a finite number."""
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        raise ValueError(f"t must be a finite number, got {t!r}")


class Server:
    """Honest-but-curious storage: stores what it is given, logs what it sees.

    Attributes:
        view: the writer every observed operation goes to. The protocol reads
            view.next_seq to record each request's seq range (T7).
    """

    def __init__(self, view: ViewLogWriter) -> None:
        """Create an empty server (the dictionary starts empty, Proposal §6.1).

        Args:
            view: the ViewLogWriter for this run's view.jsonl.
        """
        self.view = view
        # token -> (nonce, ct): the encrypted dictionary EDX
        self._records: dict[bytes, tuple[bytes, bytes]] = {}
        # token -> label_id: opeq as first-sight integers (D10). Ids depend only
        # on the order of first appearance, never on token bytes, so the view
        # is the same for any keys (plan §5, Theorem 3 simulator)
        self._ids: dict[bytes, int] = {}

    # --- internals ---

    def _peek_id(self, token: bytes) -> int:
        """The id `token` has or would get, without assigning it yet."""
        return self._ids.get(token, len(self._ids))

    def _log(self, ev: ViewEvent, token: bytes) -> None:
        """Write `ev`, then commit `token`'s id.

        Logging first keeps the server consistent: if the writer rejects the
        event (e.g. time going backwards), no id or record has changed.
        """
        self.view.write(ev)
        self._ids.setdefault(token, ev.label_id)

    # --- dictionary operations (Proposal §5) ---

    def put(self, token: bytes, nonce: bytes, ct: bytes, t: float) -> None:
        """Store (nonce, ct) under `token`, overwriting any earlier record.

        Logs ViewEvent.put with size = len(ct), i.e. |v| + 16 (D12).

        Args:
            token: the label token t_j.
            nonce: the record's nonce.
            ct: the ciphertext with its tag.
            t: simulated time of the operation.

        Raises:
            ValueError: if token, nonce or ct is not bytes, or t is not finite.
            ViewLogError: if t is earlier than the previous logged operation.
        """
        _check_bytes("token", token)
        _check_bytes("nonce", nonce)
        _check_bytes("ct", ct)
        _check_time(t)
        # SECURITY: only (op, label_id, size, seq, t) reach the view; the token,
        # nonce and ciphertext must never be logged (CLAUDE.md §4.1)
        ev = ViewEvent.put(self.view.next_seq, t, self._peek_id(token), len(ct))
        self._log(ev, token)
        self._records[token] = (nonce, ct)

    def get(self, token: bytes, t: float) -> tuple[bytes, bytes] | None:
        """Return the record stored under `token`, or None.

        The server sees the token even on a miss, so a Get assigns a label_id
        on first sight too (D10); `found` is logged (D11).

        Args:
            token: the label token t_j.
            t: simulated time of the operation.

        Returns:
            (nonce, ct), or None if nothing is stored under `token`.

        Raises:
            ValueError: if token is not bytes or t is not finite.
            ViewLogError: if t is earlier than the previous logged operation.
        """
        _check_bytes("token", token)
        _check_time(t)
        rec = self._records.get(token)
        ev = ViewEvent.get(self.view.next_seq, t, self._peek_id(token), rec is not None)
        self._log(ev, token)
        return rec

    @property
    def n_records(self) -> int:
        """Number of stored records (distinct tokens that have been Put)."""
        return len(self._records)


class MaliciousServer(Server):
    """A server that also tampers with stored records (integrity tests only).

    Tampering is the server's own action, not a client operation, so it is
    not logged: the view records only what the client asks for (§6.1).
    """

    def swap(self, token_a: bytes, token_b: bytes) -> None:
        """Exchange the records stored under two tokens.

        With same-length values this is the LMCache substitution of
        Proposition 7, item 2; SecureKV must reject both (Theorem 4).

        Raises:
            ValueError: if either token has no stored record.
        """
        for name, tok in (("token_a", token_a), ("token_b", token_b)):
            _check_bytes(name, tok)
            if tok not in self._records:
                raise ValueError(f"{name} has no stored record")
        self._records[token_a], self._records[token_b] = (
            self._records[token_b],
            self._records[token_a],
        )

    def copy(self, src: bytes, dst: bytes) -> None:
        """Store `src`'s record under `dst` as well, replacing anything there.

        Used for cross-domain substitution (Corollary 5) and replay.

        Raises:
            ValueError: if `src` has no stored record.
        """
        _check_bytes("src", src)
        _check_bytes("dst", dst)
        if src not in self._records:
            raise ValueError("src has no stored record")
        self._records[dst] = self._records[src]
