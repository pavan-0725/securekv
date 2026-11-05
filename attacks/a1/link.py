"""A1 step 3: link the turns of multi-turn conversations (Phase T12).

Implements: Proposition 1 item 2 (shared block prefixes between requests of a
domain) applied to chat: turn k+1's prompt is turn k's x || y plus new user
text, so it reuses every block turn k cached (Proposal §8.2).
Rule: creator[label] = the request whose Put first introduced the label. For
request r', take its deepest hit (last found Get); r = creator[deepest hit].
Link r -> r' iff that label is the LAST label r created: r' reused everything
r cached, its prompt and its output. A deepest hit inside a shared system
prompt was created by a request that also created later blocks, so it is
not a link.
Expected failure modes (to report, not hide): a turn that created no labels
(all hits, no decode blocks) cannot be a parent, so its successor links past
it; two conversations with an identical opening can produce a false link;
templates that re-render history (prefix_ok = False) break reuse.
Role: third stage of attacks.a1.a1_structure.
Public API: find_parents, build_conversations, Conversation.
Decisions applied: D10, D11, D17.
"""

from __future__ import annotations

from dataclasses import dataclass

from attacks.a1.segment import InferredRequest


def find_parents(reqs: list[InferredRequest]) -> list[int | None]:
    """Parent (previous turn) of each inferred request, or None.

    Args:
        reqs: inferred requests in view order.

    Returns:
        parents[i] = idx of the request i continues, or None.
    """
    creator: dict[int, int] = {}
    last_created: dict[int, int] = {}
    parents: list[int | None] = []
    for r in reqs:
        # Step 1: deepest hit. Hits are a prefix of the Gets (lookup stops at
        # the first miss), so the last found Get is the deepest shared block
        hits = [lid for lid, found in r.gets if found]
        parent = None
        if hits:
            deepest = hits[-1]
            c = creator.get(deepest)
            # Step 2: link only if r reused EVERYTHING its creator cached
            if c is not None and c != r.idx and last_created.get(c) == deepest:
                parent = c
        parents.append(parent)
        # Step 3: record what r introduces. Decode Puts of labels that already
        # exist (D17) do not create anything
        for lid in r.prefill + r.decode:
            if lid not in creator:
                creator[lid] = r.idx
                last_created[r.idx] = lid
    return parents


@dataclass(frozen=True)
class Conversation:
    """A chain of linked requests.

    Attributes:
        conv: inferred conversation id, "conv-<idx of its first request>".
        requests: request idxs in turn order (by depth, then view order).
        branching: True if some request has more than one child, i.e. the
            links do not form a single chain (a failure mode).
    """

    conv: str
    requests: list[int]
    branching: bool


def build_conversations(parents: list[int | None]) -> tuple[list[Conversation], list[int],
                                                            list[str]]:
    """Follow parent links into conversations.

    Args:
        parents: output of find_parents.

    Returns:
        (conversations, turn of each request, conv id of each request).
        A request's turn is its depth below its root (root = turn 0).
    """
    n = len(parents)
    turn = [0] * n
    root = list(range(n))
    children: dict[int, int] = {}
    # parents always precede children in view order, so one forward pass works
    for i, p in enumerate(parents):
        if p is not None:
            turn[i] = turn[p] + 1
            root[i] = root[p]
            children[p] = children.get(p, 0) + 1
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(root[i], []).append(i)
    convs = []
    for r, idxs in members.items():
        idxs.sort(key=lambda i: (turn[i], i))
        convs.append(Conversation(conv=f"conv-{r}", requests=idxs,
                                  branching=any(children.get(i, 0) > 1 for i in idxs)))
    return convs, turn, [f"conv-{root[i]}" for i in range(n)]
