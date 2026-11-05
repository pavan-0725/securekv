"""Synthetic users, organisations and tenant domains (Phase T10).

Implements: domain granularity of Proposal §8.3 (global, per organisation,
per user; decisions D7). The domain d enters every label through t_0
(Proposal §5), so it decides which requests can share cache entries and
which pairs of requests the server can compare (Proposition 1, item 2).
Role: the trace generator (T11) assigns users/orgs once per run, then maps
each conversation to its domain string for protocol.Request.domain.
Public API: assign_users_and_orgs, domain_for.
Decisions applied: D7.
"""

from __future__ import annotations

import random
from dataclasses import replace

from securekv.params import GRANULARITIES
from traces.workloads.multiturn import Conversation


def assign_users_and_orgs(
    convs: list[Conversation], n_orgs: int, rng: random.Random
) -> list[Conversation]:
    """Give each conversation its own user, and each user a uniform random org.

    OURS: public datasets carry no user ids, so every conversation is a
    distinct user ("user-<i>" in list order); users are spread over n_orgs
    organisations ("org-<j>") uniformly at random.

    Args:
        convs: conversations, e.g. from load_conversations.
        n_orgs: number of organisations.
        rng: seeded source for the org draw.

    Returns:
        New Conversation objects with user_id and org_id set (inputs unchanged).

    Raises:
        ValueError: if n_orgs <= 0.
    """
    if n_orgs <= 0:
        raise ValueError(f"n_orgs must be > 0, got {n_orgs}")
    return [
        replace(c, user_id=f"user-{i}", org_id=f"org-{rng.randrange(n_orgs)}")
        for i, c in enumerate(convs)
    ]


def domain_for(conv: Conversation, granularity: str) -> str:
    """The tenant domain d of a conversation under a granularity (D7).

    Args:
        conv: a conversation with user_id and org_id assigned.
        granularity: "global", "org" or "user".

    Returns:
        "global", conv.org_id or conv.user_id. The three namespaces never
        overlap ("global" / "org-*" / "user-*").

    Raises:
        ValueError: on an unknown granularity or an unassigned id.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    if granularity == "global":
        # one domain: every user can share every cached prefix (most reuse,
        # and the server can compare all pairs of requests)
        return "global"
    d = conv.org_id if granularity == "org" else conv.user_id
    if not d:
        raise ValueError(f"conversation {conv.conv_id!r} has no {granularity} id assigned")
    return d
