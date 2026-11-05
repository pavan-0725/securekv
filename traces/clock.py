"""The simulated clock: conversation arrivals and user think time (Phase T10).

Implements: the timing model of decisions D9. Order and timing of operations
are part of the leakage (Proposal §6.1, Proposition 1 item 3), so traces need
plausible arrival times; per-token prefill/decode latency is applied in
securekv.protocol.
Role: the trace generator (T11) draws each conversation's start time and,
after every turn, the gap before the user's next turn.
Public API: conversation_starts, think_time.
Decisions applied: D9.
"""

from __future__ import annotations

import random

from securekv.params import TimingConfig


def conversation_starts(n: int, rate: float, rng: random.Random) -> list[float]:
    """Start times of n conversations from a Poisson process.

    Args:
        n: number of conversations.
        rate: arrivals per second (TimingConfig.conv_arrival_rate).
        rng: seeded source.

    Returns:
        n non-decreasing times; gaps are i.i.d. exponential with mean 1/rate,
        the first measured from t = 0.

    Raises:
        ValueError: if n < 0 or rate <= 0.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    starts, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(rate)
        starts.append(t)
    return starts


def think_time(timing: TimingConfig, rng: random.Random) -> float:
    """Gap between a reply ending and the user's next turn arriving.

    Args:
        timing: provides think_time_mean (seconds).
        rng: seeded source.

    Returns:
        An exponential draw with mean think_time_mean; 0.0 if the mean is 0.
    """
    if timing.think_time_mean == 0:
        return 0.0
    return rng.expovariate(1.0 / timing.think_time_mean)
