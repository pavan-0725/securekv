"""A1 step 2: request lengths from block counts and timing (Phase T12).

Implements: Proposition 1 item 1 (request lengths: complete prompt blocks and
blocks completed in generation). From an inferred request:
    h = found Gets,  p = h + |prefill|,  o = |decode|
    |x|       in [pB, pB + B - 1]
    |x| + |y| in [(p + o)B, (p + o)B + B - 1]
    |y|       in [max(0, (o - 1)B + 1), (o + 1)B - 1]
OURS, "A1-T": timing is part of the leakage (§6.1), and latency grows with
work: t_prefill - t_get ~ a * (|x| - hB), t_decode - t_prefill ~ b * |y|.
Fitting a and b across requests (least squares through the origin, against
interval midpoints) gives token-resolution estimates, reported separately
from the block-level A1 and clamped into the block-level intervals.
Role: second stage of attacks.a1.a1_structure.
Public API: Lengths, block_lengths, TimingFit, fit_timing, timing_estimates.
Decisions applied: D4, D5, D9.
"""

from __future__ import annotations

from dataclasses import dataclass

from attacks.a1.segment import InferredRequest

# --- block-level lengths (Proposition 1 item 1) ---


@dataclass(frozen=True)
class Lengths:
    """Block counts and the token intervals they imply (all bounds inclusive)."""

    h: int
    p: int
    o: int
    x_lo: int
    x_hi: int
    y_lo: int
    y_hi: int

    @property
    def x_mid(self) -> float:
        """Midpoint estimate of |x| (no timing)."""
        return (self.x_lo + self.x_hi) / 2

    @property
    def y_mid(self) -> float:
        """Midpoint estimate of |y| (no timing)."""
        return (self.y_lo + self.y_hi) / 2


def block_lengths(req: InferredRequest, B: int) -> Lengths:
    """Prompt/output block counts and token intervals of one request.

    Args:
        req: an inferred request.
        B: block size (public: engine configuration).

    Returns:
        Lengths. If segmentation was right, the true |x| and |y| always lie in
        the intervals (the "coverage must be 100%" check of the evaluation).

    Raises:
        ValueError: if B <= 0.
    """
    if B <= 0:
        raise ValueError(f"B must be > 0, got {B}")
    h = sum(found for _, found in req.gets)
    # every prompt block is either a hit or prefilled (Proposal §4.2 steps 1-2)
    p = h + len(req.prefill)
    o = len(req.decode)
    # the partial final block is never stored (D4), hence the B - 1 slack
    return Lengths(
        h=h, p=p, o=o,
        x_lo=p * B, x_hi=p * B + B - 1,
        y_lo=max(0, (o - 1) * B + 1), y_hi=(o + 1) * B - 1,
    )


# --- A1-T: timing (OURS) ---


@dataclass(frozen=True)
class TimingFit:
    """Fitted seconds per token; None when no request constrains the rate."""

    prefill_s_per_token: float | None
    decode_s_per_token: float | None
    n_prefill: int
    n_decode: int


def _through_origin(pairs: list[tuple[float, float]]) -> float | None:
    """Least-squares slope of y = s * x through the origin, over (x, y) pairs."""
    sxx = sum(x * x for x, _ in pairs)
    return sum(x * y for x, y in pairs) / sxx if sxx > 0 else None


def fit_timing(reqs: list[InferredRequest], lengths: list[Lengths], B: int) -> TimingFit:
    """Fit the prefill and decode rates from requests whose phases are visible.

    Prefill: requests with both a Get group and a prefill group,
        t_prefill - t_get vs. (x_mid - hB).
    Decode: requests with both a prefill group and a decode group,
        t_decode - t_prefill vs. y_mid.
    Only meaningful for decode_store="end", where t_decode is t_end.
    """
    pf, dc = [], []
    for r, n in zip(reqs, lengths):
        if r.t_get is not None and r.t_prefill is not None:
            pf.append((n.x_mid - n.h * B, r.t_prefill - r.t_get))
        if r.t_prefill is not None and r.t_decode is not None:
            dc.append((n.y_mid, r.t_decode - r.t_prefill))
    return TimingFit(_through_origin(pf), _through_origin(dc), len(pf), len(dc))


def timing_estimates(
    req: InferredRequest, n: Lengths, fit: TimingFit, B: int
) -> tuple[float | None, float | None]:
    """Token-resolution (|x|, |y|) estimates from timing, or None where unknown.

    |x|: hB + (t_prefill - t_get) / a when both times are visible. With all
         Gets hit there is no prefill time; then |x| stays unknown here.
    |y|: (t_decode - t_prefill) / b; if there was no prefill group but there
         were Gets, t_prefill is taken as t_get + a * (x_mid - hB) (small,
         since h = p leaves under one block to prefill).
    A request with no Gets has no observable start time, so no estimate.
    Estimates are clamped into the block-level intervals, which always hold.
    """
    a, b = fit.prefill_s_per_token, fit.decode_s_per_token
    x_t = y_t = None
    if a and req.t_get is not None and req.t_prefill is not None:
        x_t = n.h * B + (req.t_prefill - req.t_get) / a
    if b and req.t_decode is not None:
        t_pf = req.t_prefill
        if t_pf is None and req.t_get is not None and a:
            t_pf = req.t_get + a * (n.x_mid - n.h * B)
        if t_pf is not None:
            y_t = (req.t_decode - t_pf) / b

    def clamp(v: float | None, lo: int, hi: int) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    return clamp(x_t, n.x_lo, n.x_hi), clamp(y_t, n.y_lo, n.y_hi)
