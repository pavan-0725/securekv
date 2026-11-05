"""The server's view: one record per dictionary operation (Phase T2).

Implements: the leakage profile of Proposal §6.1, L_Put = (put, opeq(l), |v|)
and L_Get = (get, opeq(l)), plus the order and timing of operations.
Role: store.Server writes one ViewEvent per Put/Get to view.jsonl; attacks
read it back with read_view. This is the ONLY project module attack code may
import (decisions D15), so every field here is, by construction, leakage.
Public API: ViewEvent, ViewLogWriter, read_view, ViewLogError.
Decisions applied: D10, D11, D12, D15.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Any

# Key sets per op. SECURITY: never extend these. The view must be exactly the
# leakage; a token, nonce, ciphertext or request id here would break the
# simulation argument of Theorem 3 and hand attacks ground truth (CLAUDE.md §4).
_PUT_KEYS = frozenset({"seq", "t", "op", "label_id", "size"})
_GET_KEYS = frozenset({"seq", "t", "op", "label_id", "found"})


class ViewLogError(ValueError):
    """A view record or file that violates the schema, seq or time order."""


def _is_int(x: Any) -> bool:
    # bool is a subclass of int in Python; a JSON true must not pass as an id
    return isinstance(x, int) and not isinstance(x, bool)


# --- the event record ---


@dataclass(frozen=True)
class ViewEvent:
    """One server-observed operation.

    Attributes:
        seq: position in the view, 0, 1, 2, ... (operation order).
        t: simulated time of the operation, in seconds (timing leakage).
        op: "put" or "get".
        label_id: opeq(l) as an integer the server assigns on first sight of
            a label token (D10); equal ids mean equal labels.
        size: for a put, len(ciphertext) as stored = |v| + 16 (D12); None for a get.
        found: for a get, whether a record existed (D11); None for a put.
    """

    seq: int
    t: float
    op: str
    label_id: int
    size: int | None = None
    found: bool | None = None

    def __post_init__(self) -> None:
        if not _is_int(self.seq) or self.seq < 0:
            raise ViewLogError(f"seq must be an int >= 0, got {self.seq!r}")
        if isinstance(self.t, bool) or not isinstance(self.t, (int, float)):
            raise ViewLogError(f"t must be a number, got {self.t!r}")
        if not math.isfinite(self.t) or self.t < 0:
            raise ViewLogError(f"t must be finite and >= 0, got {self.t!r}")
        if not _is_int(self.label_id) or self.label_id < 0:
            raise ViewLogError(f"label_id must be an int >= 0, got {self.label_id!r}")
        if self.op == "put":
            if not _is_int(self.size) or self.size < 0:
                raise ViewLogError(f"put needs size as an int >= 0, got {self.size!r}")
            if self.found is not None:
                raise ViewLogError("put must not carry found")
        elif self.op == "get":
            if not isinstance(self.found, bool):
                raise ViewLogError(f"get needs found as a bool, got {self.found!r}")
            if self.size is not None:
                raise ViewLogError("get must not carry size")
        else:
            raise ViewLogError(f"op must be 'put' or 'get', got {self.op!r}")

    @classmethod
    def put(cls, seq: int, t: float, label_id: int, size: int) -> ViewEvent:
        """L_Put = (put, opeq(l), |v|) at position `seq` and time `t`."""
        return cls(seq=seq, t=float(t), op="put", label_id=label_id, size=size)

    @classmethod
    def get(cls, seq: int, t: float, label_id: int, found: bool) -> ViewEvent:
        """L_Get = (get, opeq(l)) at position `seq` and time `t`, plus found (D11)."""
        return cls(seq=seq, t=float(t), op="get", label_id=label_id, found=found)

    def to_json(self) -> str:
        """One JSON line, fixed key order, no whitespace.

        The output depends only on the field values, so two runs with the
        same leakage give byte-identical files (plan §5, key independence).
        """
        d: dict[str, Any] = {"seq": self.seq, "t": self.t, "op": self.op,
                             "label_id": self.label_id}
        if self.op == "put":
            d["size"] = self.size
        else:
            d["found"] = self.found
        return json.dumps(d, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> ViewEvent:
        """Parse one line; exact key set per op, so no extra field can slip in.

        Raises:
            ViewLogError: on malformed JSON, missing or extra keys, or bad values.
        """
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ViewLogError(f"not JSON: {line[:80]!r}") from e
        if not isinstance(d, dict):
            raise ViewLogError(f"record must be a JSON object, got {line[:80]!r}")
        expected = {"put": _PUT_KEYS, "get": _GET_KEYS}.get(d.get("op"))
        if expected is None:
            raise ViewLogError(f"op must be 'put' or 'get', got {d.get('op')!r}")
        if set(d) != expected:
            raise ViewLogError(f"{d['op']} record keys {sorted(d)} != {sorted(expected)}")
        if isinstance(d["t"], int) and not isinstance(d["t"], bool):
            d["t"] = float(d["t"])
        return cls(**d)


# --- writing ---


class ViewLogWriter:
    """Appends ViewEvents to a view.jsonl file, enforcing seq and time order.

    The server takes `next_seq` for the event it is about to log; the protocol
    reads it before and after a request to record the request's seq range.
    """

    def __init__(self, path: str | Path) -> None:
        """Create (or truncate) the file at `path`, making parent dirs."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f: IO[str] | None = self.path.open("w", encoding="utf-8")
        self._next_seq = 0
        self._last_t = 0.0

    @property
    def next_seq(self) -> int:
        """The seq the next written event must carry."""
        return self._next_seq

    def write(self, ev: ViewEvent) -> None:
        """Append one event.

        Raises:
            ViewLogError: if the writer is closed, ev.seq != next_seq, or ev.t is
                earlier than the previous event (the view is a time-ordered stream).
        """
        if self._f is None:
            raise ViewLogError("writer is closed")
        if ev.seq != self._next_seq:
            raise ViewLogError(f"expected seq {self._next_seq}, got {ev.seq}")
        if ev.t < self._last_t:
            raise ViewLogError(f"time went backwards: {ev.t} < {self._last_t} at seq {ev.seq}")
        self._f.write(ev.to_json() + "\n")
        self._next_seq += 1
        self._last_t = ev.t

    def close(self) -> None:
        """Flush and close; safe to call twice."""
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> ViewLogWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


# --- reading ---


def read_view(path: str | Path) -> Iterator[ViewEvent]:
    """Yield the events of a view.jsonl file, validating as it goes.

    Args:
        path: the view file.

    Yields:
        ViewEvents in file order.

    Raises:
        ViewLogError: on a schema violation, seqs that are not 0, 1, 2, ...,
            or decreasing timestamps. The message names the line number.
    """
    expected_seq = 0
    last_t = 0.0
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                raise ViewLogError(f"{path}:{lineno}: empty line")
            try:
                ev = ViewEvent.from_json(line)
            except ViewLogError as e:
                raise ViewLogError(f"{path}:{lineno}: {e}") from e
            if ev.seq != expected_seq:
                raise ViewLogError(f"{path}:{lineno}: expected seq {expected_seq}, got {ev.seq}")
            if ev.t < last_t:
                raise ViewLogError(f"{path}:{lineno}: time went backwards ({ev.t} < {last_t})")
            expected_seq += 1
            last_t = ev.t
            yield ev
