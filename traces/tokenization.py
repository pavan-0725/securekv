"""Chat conversations -> per-turn prompt and output tokens (Phase T9).

Implements: the request model of Proposal §4.2 for multi-turn chat. Turn k is
a request with prompt x_k (the chat template applied to the conversation up to
user message k, plus the generation prompt) and output y_k (the assistant
reply as the template renders it). If the template renders history stably,
x_{k+1} starts with x_k || y_k, so turn k+1 reuses every cached block of turn
k: the structure attack A1 links on (Proposal §8.2).
Role: the trace generator (T11) calls render_turns on each conversation with
the tokenizer from load_tokenizer and turns each Turn into a protocol.Request.
Public API: TokenizerLike, Turn, render_turns, load_tokenizer.
Decisions applied: D1.

Note: some templates (Qwen2.5's, for example) insert a default system prompt
when the conversation has none. Every request then shares its first block(s)
in a global domain. That is real behaviour, so it is kept, not stripped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

_ROLES = ("system", "user", "assistant")


class TokenizerLike(Protocol):
    """The part of a Hugging Face tokenizer this module needs."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        """Render `messages` with the model's chat template and tokenise."""
        ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Tokenise plain text (used only when the template splits a reply)."""
        ...


@dataclass(frozen=True)
class Turn:
    """One user turn as a request.

    Attributes:
        x: prompt tokens, generation prompt included.
        y: output tokens, including the template's end-of-turn tokens, so that
            x || y lines up with the next turn's prompt.
        prefix_ok: True if the next turn's prompt really starts with x || y
            (always True for the last turn) and y came from the template.
    """

    x: tuple[int, ...]
    y: tuple[int, ...]
    prefix_ok: bool


# --- validation ---


def _user_indices(messages: Sequence[dict[str, Any]]) -> list[int]:
    """Indices of user messages, after checking the conversation's shape.

    Shape: an optional leading system message, then user/assistant pairs,
    ending with an assistant reply; every content a str.

    Raises:
        ValueError: naming the first message that breaks the shape.
    """
    if not messages:
        raise ValueError("conversation has no messages")
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in _ROLES:
            raise ValueError(f"message {i} has no valid role: {m!r}")
        if not isinstance(m.get("content"), str):
            raise ValueError(f"message {i} content must be a str")
    start = 1 if messages[0]["role"] == "system" else 0
    body = messages[start:]
    if not body or len(body) % 2:
        raise ValueError("conversation must be user/assistant pairs ending with an assistant")
    for i, m in enumerate(body):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected:
            raise ValueError(f"message {start + i} should be {expected}, got {m['role']}")
    return list(range(start, len(messages), 2))


# --- rendering ---


def render_turns(messages: list[dict[str, str]], tok: TokenizerLike) -> list[Turn]:
    """Split a conversation into per-turn (x_k, y_k) token sequences.

    For user turn k (Proposal §4.2 request = prompt x, output y):
      1. x_k = template(messages through user k, generation prompt on).
      2. full_k = template(messages through assistant k, generation prompt off).
         If full_k starts with x_k, y_k = the rest of full_k. Otherwise the
         template renders the reply differently from the generation prompt:
         y_k = tokens of the reply text alone, and the turn is not ok.
      3. prefix_ok_k = x_{k+1} starts with full_k (last turn: True).

    Args:
        messages: [{"role": ..., "content": ...}, ...] with an optional leading
            system message, then alternating user/assistant, ending with assistant.
        tok: the model's tokenizer.

    Returns:
        One Turn per user message.

    Raises:
        ValueError: if the conversation does not have that shape.
    """
    users = _user_indices(messages)
    # Step 1: prompts for every turn (needed for step 3 as well)
    xs = [list(tok.apply_chat_template(messages[: u + 1], tokenize=True,
                                       add_generation_prompt=True)) for u in users]
    turns: list[Turn] = []
    for k, u in enumerate(users):
        x = xs[k]
        # Step 2: the reply as the template renders it after the prompt
        full = list(tok.apply_chat_template(messages[: u + 2], tokenize=True,
                                            add_generation_prompt=False))
        y_ok = full[: len(x)] == x
        y = full[len(x):] if y_ok else list(
            tok.encode(messages[u + 1]["content"], add_special_tokens=False)
        )
        # Step 3: does the next prompt extend x || y? If a template re-renders
        # history (e.g. strips reasoning), turn k+1 cannot reuse turn k's blocks
        nxt_ok = k + 1 == len(users) or xs[k + 1][: len(full)] == full
        turns.append(Turn(x=tuple(x), y=tuple(y), prefix_ok=y_ok and nxt_ok))
    return turns


# --- the real tokenizer (network / cache on first use) ---


class _HFTokenizer:
    """Adapter that always returns plain lists of ints.

    Depending on the transformers version, apply_chat_template(tokenize=True)
    returns a list or a dict-like BatchEncoding; this hides the difference.
    """

    def __init__(self, hf: Any) -> None:
        self._hf = hf

    @staticmethod
    def _ids(out: Any) -> list[int]:
        if hasattr(out, "keys") and "input_ids" in out:
            out = out["input_ids"]
        return [int(t) for t in out]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        """See TokenizerLike.apply_chat_template."""
        return self._ids(self._hf.apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """See TokenizerLike.encode."""
        return self._ids(self._hf.encode(text, add_special_tokens=add_special_tokens))


def load_tokenizer(name: str) -> TokenizerLike:
    """Load a Hugging Face tokenizer by name (tokenizer only, no weights; D1).

    Args:
        name: model id, e.g. "Qwen/Qwen2.5-0.5B-Instruct".

    Returns:
        A TokenizerLike wrapping transformers.AutoTokenizer.

    Raises:
        ImportError: if the `traces` extra (transformers) is not installed.
    """
    # imported here so the rest of the package, and CI, never need transformers
    from transformers import AutoTokenizer

    return _HFTokenizer(AutoTokenizer.from_pretrained(name))
