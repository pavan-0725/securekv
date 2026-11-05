"""The access protocol: one inference request as dictionary operations (Phase T7).

Implements: Proposal §4.2. For prompt x and output y in domain d:
  1. Lookup: Get(l_1), Get(l_2), ... stopping at the first miss; h = hits.
  2. Prefill: Put(l_j, v_j) for h < j <= floor(|x| / B).
  3. Decode: after generating y, Put the blocks completed in generation,
     with labels of x || y.
Timing follows the simulated clock of decisions D9.
Role: the trace generator (T11) calls serve_request once per request in
service order; it drives the client (and so the server's view log) and
returns the request's ground truth for truth.jsonl.
Public API: Request, serve_request.
Decisions applied: D4, D5, D6, D8, D9, D17, D18.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from securekv.client import Client
from securekv.params import RunConfig
from securekv.truthlog import TruthRecord


@dataclass(frozen=True)
class Request:
    """One user turn as served: prompt x, generated output y, and metadata.

    Attributes:
        request_id: service order, assigned by the generator.
        conv_id: conversation id.
        turn: turn index within the conversation.
        domain: tenant domain d (global, org id or user id, D7).
        x: prompt tokens (chat template applied, T9).
        y: output tokens, including the template's end-of-turn tokens.
        arrival_t: when the request arrived.
        prefix_ok: whether x extends the previous turn's x || y (T9).
    """

    request_id: int
    conv_id: str
    turn: int
    domain: str
    x: tuple[int, ...]
    y: tuple[int, ...]
    arrival_t: float
    prefix_ok: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.x, tuple) or not isinstance(self.y, tuple):
            raise ValueError(
                f"x and y must be tuples, got {type(self.x).__name__}, {type(self.y).__name__}"
            )


def serve_request(
    client: Client,
    req: Request,
    cfg: RunConfig,
    start_t: float,
    rng: random.Random,
) -> tuple[TruthRecord, float]:
    """Run one request through lookup, prefill and decode (Proposal §4.2).

    Args:
        client: the client; its server's view writer receives every event.
        req: the request.
        cfg: run configuration (B, mu, decode_store, value_size, timing).
        start_t: when service starts; >= req.arrival_t (serial service, D8).
        rng: source of latency jitter; seed it for reproducible views.

    Returns:
        (truth, end_t): the request's TruthRecord and the time generation ends.
        Every event of the request is at a time <= end_t.

    Raises:
        ValueError: if start_t < req.arrival_t.
    """
    if start_t < req.arrival_t:
        raise ValueError(f"start_t {start_t} is before arrival_t {req.arrival_t}")
    B = cfg.block_size
    mu = cfg.model_id
    timing = cfg.timing
    view = client.server.view
    seq_before = view.next_seq
    # D6: dummy value of constant size; |v| carries no information per (model, B)
    v = bytes(cfg.value_size)

    def jit() -> float:
        # D9: relative latency jitter, 1 + U(-jitter, jitter)
        return 1 + rng.uniform(-timing.jitter, timing.jitter)

    # Step 1: labels of x || y. Prefix closure means labels[:p] are the prompt's
    # own labels l_j(d, x); labels[p:total] are blocks completed in generation.
    # The partial final block gets no label and is never stored (D4).
    nx, ny = len(req.x), len(req.y)
    labels = client.labels(req.domain, mu, req.x + req.y, B)
    p = nx // B  # block p ends at pB <= |x|
    total = (nx + ny) // B

    # Step 2: lookup at start_t (Proposal §4.2 step 1). Stop at the first miss,
    # so an empty cache costs one Get and a full hit costs p Gets and no miss
    h = 0
    for j in range(p):
        if client.get(labels[j], start_t) is None:
            break
        h += 1

    # Step 3: prefill the uncached prompt suffix (Proposal §4.2 step 2), h < j <= p
    t_pf = start_t + timing.prefill_s_per_token * (nx - h * B) * jit()
    for j in range(h, p):
        client.put(labels[j], v, t_pf)

    # Step 4: decode (Proposal §4.2 step 3). Decode blocks are Put without a
    # lookup, even if the label already exists (D17)
    t_end = t_pf + timing.decode_s_per_token * ny * jit()
    if cfg.decode_store == "end":
        # D5 default: one burst after generation
        for j in range(p, total):
            client.put(labels[j], v, t_end)
    else:
        # D5 "incremental": block j (0-based) is complete once (j+1)B tokens of
        # x || y exist, i.e. after (j+1)B - |x| generated tokens
        t_prev = t_pf
        for j in range(p, total):
            t_j = t_pf + timing.decode_s_per_token * ((j + 1) * B - nx) * jit()
            # non-decreasing (spec); OURS: capped at t_end, since a block cannot
            # complete after generation ends and the next request starts at t_end
            t_j = min(max(t_j, t_prev), t_end)
            client.put(labels[j], v, t_j)
            t_prev = t_j

    # Step 5: ground truth; seq range is inclusive, None if no events (D18)
    seq_after = view.next_seq
    has_events = seq_after > seq_before
    truth = TruthRecord(
        request_id=req.request_id,
        conv_id=req.conv_id,
        turn=req.turn,
        domain=req.domain,
        arrival_t=req.arrival_t,
        prompt_tokens=nx,
        output_tokens=ny,
        prompt_blocks=p,
        decode_blocks=total - p,
        hits=h,
        seq_start=seq_before if has_events else None,
        seq_end=seq_after - 1 if has_events else None,
        prefix_ok=req.prefix_ok,
        extra={"start_t": start_t, "t_prefill": t_pf, "end_t": t_end},
    )
    return truth, t_end
