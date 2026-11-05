"""Load and sample multi-turn chat conversations (Phase T10).

Implements: the workload for attack A1 (Proposal §8.2, §8.4): real
multi-turn conversations, each of which becomes a sequence of requests whose
turn k+1 extends turn k.
Role: the trace generator (T11) calls load_conversations on a normalised
JSONL file, then assigns users/orgs (traces.domains) and tokenises each
conversation (traces.tokenization).
Public API: Conversation, load_conversations.
Decisions applied: D1.

Input format (normalised JSONL, one conversation per line):
    {"conv_id": "...", "messages": [{"role": "user"|"assistant"|"system",
                                     "content": "..."}, ...]}
traces/workloads/convert_sharegpt.py writes this format.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Conversation:
    """One conversation and the synthetic tenant it belongs to.

    Attributes:
        conv_id: unique id from the dataset.
        user_id: synthetic user; "" until traces.domains assigns one (datasets
            carry no user ids).
        org_id: synthetic organisation; "" until assigned.
        messages: [{"role", "content"}, ...], optional leading system message,
            then alternating user/assistant, ending with assistant.
    """

    conv_id: str
    user_id: str
    org_id: str
    messages: list[dict[str, str]] = field(default_factory=list)

    @property
    def n_user_turns(self) -> int:
        """Number of user messages, i.e. requests this conversation produces."""
        return sum(m["role"] == "user" for m in self.messages)


def _user_turns(messages: Any) -> int | None:
    """User-turn count if `messages` has the accepted shape, else None.

    Accepted: a list of {"role", "content"} dicts with non-blank str content,
    an optional leading system message, then user/assistant alternating,
    ending with an assistant reply (so every turn has an output y).
    """
    if not isinstance(messages, list) or not messages:
        return None
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            return None
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
    body = messages[1:] if messages[0]["role"] == "system" else messages
    if not body or len(body) % 2:
        return None
    for i, m in enumerate(body):
        if m["role"] != ("user" if i % 2 == 0 else "assistant"):
            return None
    return len(body) // 2


def load_conversations(
    path: str | Path,
    n: int,
    seed: int,
    *,
    min_user_turns: int = 2,
    max_user_turns: int = 10,
) -> list[Conversation]:
    """Read a normalised JSONL file, filter, and sample n conversations.

    Args:
        path: the normalised JSONL file.
        n: number of conversations to return.
        seed: seed for random.Random; same file + seed -> same sample and order.
        min_user_turns: drop conversations with fewer user turns. The default 2
            keeps only conversations with at least one turn to link (A1).
        max_user_turns: drop conversations with more user turns.

    Returns:
        n Conversations in sampled order, with user_id and org_id unset ("").

    Raises:
        ValueError: on a line that is not a JSON object with a str conv_id, a
            duplicate conv_id, bad turn bounds, or fewer than n eligible
            conversations.
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if not 1 <= min_user_turns <= max_user_turns:
        raise ValueError(f"need 1 <= min_user_turns <= max_user_turns, got "
                         f"{min_user_turns}, {max_user_turns}")
    eligible: list[Conversation] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not JSON") from e
            if not isinstance(rec, dict) or not isinstance(rec.get("conv_id"), str):
                raise ValueError(f"{path}:{lineno}: need an object with a str conv_id")
            conv_id = rec["conv_id"]
            if conv_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate conv_id {conv_id!r}")
            seen.add(conv_id)
            # filtering, not an error: real dumps contain many unusable chats
            turns = _user_turns(rec.get("messages"))
            if turns is None or not min_user_turns <= turns <= max_user_turns:
                continue
            messages = [{"role": m["role"], "content": m["content"]} for m in rec["messages"]]
            eligible.append(Conversation(conv_id=conv_id, user_id="", org_id="",
                                         messages=messages))
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible conversations in {path}, need {n}")
    # sample from file order, so the result depends only on (file, n, seed)
    return random.Random(seed).sample(eligible, n)
