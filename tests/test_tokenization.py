"""Tests for traces.tokenization (Phase T9). No downloads except under -m network."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from traces.tokenization import Turn, render_turns

START, END = 1, 2
ROLE = {"system": 3, "user": 4, "assistant": 5}
OFFSET = 10  # byte b -> token b + OFFSET


class FakeTok:
    """Byte-level tokenizer with explicit role markers, ChatML-like.

    Each message renders as [START, role] + bytes + [END]; the generation
    prompt is [START, assistant]. Options break the template the way real
    ones break:
      strip_history: earlier assistant replies are re-rendered shortened
          (like templates that drop reasoning from history);
      gen_marker: the generation prompt carries an extra token that the
          rendered reply does not have.
    """

    def __init__(self, strip_history: bool = False, gen_marker: bool = False):
        self.strip_history = strip_history
        self.gen_marker = gen_marker

    def encode(self, text, add_special_tokens=False):
        return [b + OFFSET for b in text.encode()]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        out = []
        for i, m in enumerate(messages):
            content = m["content"]
            last = i == len(messages) - 1
            if self.strip_history and m["role"] == "assistant" and not last:
                content = content[:3]
            out += [START, ROLE[m["role"]]] + self.encode(content) + [END]
        if add_generation_prompt:
            out += [START, ROLE["assistant"]] + ([99] if self.gen_marker else [])
        return out


CONV = [
    {"role": "user", "content": "hello there"},
    {"role": "assistant", "content": "hi, how can I help?"},
    {"role": "user", "content": "explain KV caches"},
    {"role": "assistant", "content": "they store attention keys and values"},
    {"role": "user", "content": "thanks"},
    {"role": "assistant", "content": "you're welcome"},
]
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


# --- stable templates ---


def test_three_turns_line_up_and_are_all_ok():
    turns = render_turns(CONV, FakeTok())
    assert len(turns) == 3
    assert all(t.prefix_ok for t in turns)
    for k in range(2):
        # turn k+1 reuses all of turn k's prompt and output (Proposal §8.2)
        assert turns[k + 1].x[: len(turns[k].x) + len(turns[k].y)] == turns[k].x + turns[k].y


def test_prompt_ends_with_generation_prompt_and_output_with_end_of_turn():
    t0 = render_turns(CONV, FakeTok())[0]
    assert t0.x[-2:] == (START, ROLE["assistant"])
    assert t0.y == tuple(FakeTok().encode("hi, how can I help?")) + (END,)


def test_exact_tokens_of_the_first_turn():
    t0 = render_turns(CONV[:2], FakeTok())[0]
    tok = FakeTok()
    assert t0 == Turn(
        x=tuple([START, 4] + tok.encode("hello there") + [END, START, 5]),
        y=tuple(tok.encode("hi, how can I help?") + [END]),
        prefix_ok=True,
    )


def test_leading_system_message_is_part_of_every_prompt():
    turns = render_turns([SYSTEM] + CONV, FakeTok())
    sys_toks = (START, ROLE["system"], *FakeTok().encode(SYSTEM["content"]), END)
    assert len(turns) == 3
    assert all(t.x[: len(sys_toks)] == sys_toks for t in turns)
    assert all(t.prefix_ok for t in turns)


def test_single_turn_is_ok():
    (t,) = render_turns(CONV[:2], FakeTok())
    assert t.prefix_ok and isinstance(t.x, tuple) and isinstance(t.y, tuple)


# --- templates that break reuse ---


def test_template_that_rerenders_history_is_flagged():
    turns = render_turns(CONV, FakeTok(strip_history=True))
    # turns 0 and 1 are re-rendered in the next prompt; the last turn has no next
    assert [t.prefix_ok for t in turns] == [False, False, True]
    assert turns[1].x[: len(turns[0].x) + len(turns[0].y)] != turns[0].x + turns[0].y


def test_reply_not_following_the_generation_prompt_falls_back_to_plain_text():
    turns = render_turns(CONV, FakeTok(gen_marker=True))
    assert not any(t.prefix_ok for t in turns)
    assert turns[0].y == tuple(FakeTok().encode("hi, how can I help?"))


# --- malformed conversations ---


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [SYSTEM],
        [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "x"}],
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        CONV[:3],  # ends with a user message
        [CONV[0], SYSTEM, CONV[1], CONV[2]],
        [{"role": "tool", "content": "x"}, CONV[1]],
        [{"role": "user", "content": None}, CONV[1]],
    ],
)
def test_malformed_conversations_raise(messages):
    with pytest.raises(ValueError):
        render_turns(messages, FakeTok())


# --- dependencies ---


def test_importing_the_module_does_not_import_transformers():
    # CI installs only [dev]; transformers must load lazily in load_tokenizer
    code = ("import sys, traces.tokenization; "
            "sys.exit('transformers' in sys.modules)")
    repo_root = Path(__file__).resolve().parents[1]
    assert subprocess.run([sys.executable, "-c", code], cwd=repo_root).returncode == 0


@pytest.mark.network
def test_real_qwen_tokenizer_renders_prefix_consistent_turns():
    tokenization = pytest.importorskip("traces.tokenization")
    pytest.importorskip("transformers")
    tok = tokenization.load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    turns = render_turns(CONV, tok)
    assert len(turns) == 3
    assert all(t.prefix_ok for t in turns)
    assert all(isinstance(i, int) for i in turns[0].x)
    # Qwen2.5 inserts its default system prompt: every prompt shares a prefix
    a, b = render_turns(CONV[:2], tok)[0], render_turns(CONV[2:4], tok)[0]
    shared = next(i for i, (p, q) in enumerate(zip(a.x, b.x)) if p != q)
    assert shared >= 16
