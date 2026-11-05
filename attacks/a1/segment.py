"""A1 step 1: split the server's view into requests (Phase T12).

Implements: the request-boundary part of Proposition 1 item 3 (order and
timing of operations). With serial service and decode_store="end" (D5, D8)
one request produces at most three timestamp groups, in order:
  G  lookup Gets, all at start_t           (Proposal §4.2 step 1)
  P  prefill Puts, all at t_prefill        (step 2)
  D  decode Puts, all at t_end             (step 3)
The protocol forces the phases:
  - a G whose last Get missed (h < p) is always followed by a P, then maybe a D;
  - a G where every Get hit (h = p) has no P; its next Put group, if any, is D;
  - a request with no full prompt block (|x| < B) has no G and no P, only D;
  - a new request starts at every G (Gets of consecutive requests never share
    a timestamp, and a G after a Put is always a new lookup).
Known ambiguity, measured rather than hidden: a request with |x| < B whose D
follows a request without a D of its own is attached to that request.
Role: first stage of attacks.a1.a1_structure; output feeds count and link.
Public API: InferredRequest, group_events, segment.
Decisions applied: D5, D8, D10, D11.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from securekv.viewlog import ViewEvent


@dataclass
class InferredRequest:
    """One request as reconstructed from the view.

    Attributes:
        idx: position among inferred requests, 0, 1, 2, ...
        seq_start: seq of its first event (inclusive).
        seq_end: seq of its last event (inclusive).
        t_get: time of its lookup Gets, or None if it had none.
        t_prefill: time of its prefill Puts, or None.
        t_decode: time of its last decode Put, or None.
        gets: [(label_id, found)] in order.
        prefill: label_ids of prefill Puts.
        decode: label_ids of decode Puts.
    """

    idx: int
    seq_start: int
    seq_end: int
    t_get: float | None = None
    t_prefill: float | None = None
    t_decode: float | None = None
    gets: list[tuple[int, bool]] = field(default_factory=list)
    prefill: list[int] = field(default_factory=list)
    decode: list[int] = field(default_factory=list)


def group_events(events: list[ViewEvent]) -> list[list[ViewEvent]]:
    """Maximal runs of consecutive events with the same op and timestamp."""
    groups: list[list[ViewEvent]] = []
    for ev in events:
        if groups and groups[-1][-1].op == ev.op and groups[-1][-1].t == ev.t:
            groups[-1].append(ev)
        else:
            groups.append([ev])
    return groups


def segment(events: list[ViewEvent], decode_store: str = "end") -> list[InferredRequest]:
    """Split a time-ordered view into inferred requests.

    Args:
        events: the whole view, e.g. list(read_view(path)).
        decode_store: "end" (one decode burst, D5 default) or "incremental"
            (after the prefill group, every Put group until the next Get
            group is decode).

    Returns:
        Inferred requests in view order; their seq ranges partition the view.

    Raises:
        ValueError: on an unknown decode_store.
    """
    if decode_store not in ("end", "incremental"):
        raise ValueError(f"decode_store must be 'end' or 'incremental', got {decode_store!r}")
    out: list[InferredRequest] = []
    cur: InferredRequest | None = None
    # what the current request's next Put group must be: "prefill", "decode",
    # or "closed" (a further Put group belongs to a new request)
    expect = "closed"

    def start(g: list[ViewEvent]) -> InferredRequest:
        req = InferredRequest(idx=len(out), seq_start=g[0].seq, seq_end=g[-1].seq)
        out.append(req)
        return req

    for g in group_events(events):
        if g[0].op == "get":
            # Rule: every Get group is a new request's lookup
            cur = start(g)
            cur.t_get = g[0].t
            cur.gets = [(e.label_id, bool(e.found)) for e in g]
            # lookup stops at the first miss, so only the LAST Get can miss
            expect = "prefill" if not cur.gets[-1][1] else "decode"
            continue
        if cur is None or expect == "closed":
            # Puts with no open request: a request with |x| < B (no Gets, no
            # prefill), so this group is its decode burst
            cur = start(g)
            expect = "decode"
        labels = [e.label_id for e in g]
        cur.seq_end = g[-1].seq
        if expect == "prefill":
            cur.prefill, cur.t_prefill = labels, g[0].t
            expect = "decode"
        else:
            cur.decode += labels
            cur.t_decode = g[-1].t
            # "end": one decode burst closes the request; "incremental": more
            # decode groups may follow until the next Get
            expect = "closed" if decode_store == "end" else "decode"
    return out
