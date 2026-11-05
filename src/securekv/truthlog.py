"""Ground truth per request, kept apart from the server's view (Phase T2).

Implements: the experiment-side record of what each request really was
(Proposal §8: attacks see only the view; evaluation compares with this).
Role: protocol.serve_request returns a TruthRecord; the trace generator writes
it to truth.jsonl; evaluation/eval_a1 reads it. Attack code must never import
this module (decisions D15; tests/test_attack_isolation.py from T12).
Public API: TruthRecord, TruthLogWriter, read_truth, TruthLogError.
Decisions applied: D4, D15, D18.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from types import TracebackType
from typing import IO, Any


class TruthLogError(ValueError):
    """A truth record or file that violates the schema."""


def _is_int(x: Any) -> bool:
    # bool is a subclass of int; a JSON true must not pass as a count
    return isinstance(x, int) and not isinstance(x, bool)


# --- the record ---


@dataclass(frozen=True)
class TruthRecord:
    """What one request really was, and where its events sit in the view.

    Attributes:
        request_id: service order, 0, 1, 2, ...
        conv_id: conversation id from the dataset.
        turn: turn index within the conversation.
        domain: tenant domain d the request's labels were derived under.
        arrival_t: when the request arrived (service may start later, D8).
        prompt_tokens: |x|, the prompt length in tokens (a count, D18).
        output_tokens: |y|, the output length in tokens (a count, D18).
        prompt_blocks: p = floor(|x| / B).
        decode_blocks: floor((|x| + |y|) / B) - p, blocks completed in generation.
        hits: h, consecutive prompt blocks found in lookup (Proposal §4.2 step 1).
        seq_start: seq of the request's first view event, or None if it had none.
        seq_end: seq of its last view event, INCLUSIVE, or None (D18).
        prefix_ok: False if the chat template re-tokenised history, so this
            turn's prompt does not extend the previous turn's tokens (T9).
        extra: free-form JSON-serialisable details (e.g. phase timestamps).
    """

    request_id: int
    conv_id: str
    turn: int
    domain: str
    arrival_t: float
    prompt_tokens: int
    output_tokens: int
    prompt_blocks: int
    decode_blocks: int
    hits: int
    seq_start: int | None
    seq_end: int | None
    prefix_ok: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("request_id", "turn", "prompt_tokens", "output_tokens",
                     "prompt_blocks", "decode_blocks", "hits"):
            v = getattr(self, name)
            if not _is_int(v) or v < 0:
                raise TruthLogError(f"{name} must be an int >= 0, got {v!r}")
        if not isinstance(self.conv_id, str) or not isinstance(self.domain, str):
            raise TruthLogError(
                f"conv_id and domain must be str, got {self.conv_id!r}, {self.domain!r}"
            )
        if isinstance(self.arrival_t, bool) or not isinstance(self.arrival_t, (int, float)) \
                or not math.isfinite(self.arrival_t) or self.arrival_t < 0:
            raise TruthLogError(f"arrival_t must be finite and >= 0, got {self.arrival_t!r}")
        # lookup can only hit blocks that are full prompt blocks (Proposal §4.2 step 1)
        if self.hits > self.prompt_blocks:
            raise TruthLogError(f"hits {self.hits} > prompt_blocks {self.prompt_blocks}")
        if (self.seq_start is None) != (self.seq_end is None):
            raise TruthLogError(
                f"seq_start and seq_end must both be None or both set, got "
                f"{self.seq_start!r}, {self.seq_end!r}"
            )
        if self.seq_start is not None:
            if not (_is_int(self.seq_start) and _is_int(self.seq_end)) \
                    or not 0 <= self.seq_start <= self.seq_end:
                raise TruthLogError(
                    f"need ints 0 <= seq_start <= seq_end, got {self.seq_start!r}, "
                    f"{self.seq_end!r}"
                )
        if not isinstance(self.prefix_ok, bool):
            raise TruthLogError(f"prefix_ok must be a bool, got {self.prefix_ok!r}")
        if not isinstance(self.extra, dict):
            raise TruthLogError(f"extra must be a dict, got {type(self.extra).__name__}")

    @property
    def n_events(self) -> int:
        """Number of view events this request produced (0 if invisible)."""
        return 0 if self.seq_start is None else self.seq_end - self.seq_start + 1

    def to_json(self) -> str:
        """One JSON line in field order; raises TruthLogError if extra isn't JSON."""
        try:
            return json.dumps(asdict(self), separators=(",", ":"))
        except (TypeError, ValueError) as e:
            raise TruthLogError(f"record {self.request_id} is not JSON-serialisable: {e}") from e

    @classmethod
    def from_json(cls, line: str) -> TruthRecord:
        """Parse one line; the key set must equal the field set exactly."""
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise TruthLogError(f"not JSON: {line[:80]!r}") from e
        if not isinstance(d, dict):
            raise TruthLogError(f"record must be a JSON object, got {line[:80]!r}")
        expected = {f.name for f in fields(cls)}
        if set(d) != expected:
            raise TruthLogError(f"truth record keys {sorted(d)} != {sorted(expected)}")
        return cls(**d)


# --- writing and reading ---


class TruthLogWriter:
    """Appends TruthRecords to a truth.jsonl file."""

    def __init__(self, path: str | Path) -> None:
        """Create (or truncate) the file at `path`, making parent dirs."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f: IO[str] | None = self.path.open("w", encoding="utf-8")

    def write(self, rec: TruthRecord) -> None:
        """Append one record; raises TruthLogError if the writer is closed."""
        if self._f is None:
            raise TruthLogError("writer is closed")
        self._f.write(rec.to_json() + "\n")

    def close(self) -> None:
        """Flush and close; safe to call twice."""
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> TruthLogWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_truth(path: str | Path) -> Iterator[TruthRecord]:
    """Yield the records of a truth.jsonl file, validating each.

    Raises:
        TruthLogError: on a malformed record; the message names the line number.
    """
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                raise TruthLogError(f"{path}:{lineno}: empty line")
            try:
                yield TruthRecord.from_json(line)
            except TruthLogError as e:
                raise TruthLogError(f"{path}:{lineno}: {e}") from e
