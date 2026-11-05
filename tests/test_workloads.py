"""Tests for traces.workloads (Phase T10): loading, filtering, sampling, conversion."""

from __future__ import annotations

import copy
import json

import pytest

from traces.workloads.convert_sharegpt import convert, convert_record, main
from traces.workloads.multiturn import Conversation, load_conversations


def _msgs(n_turns: int, system: bool = False, tag: str = "") -> list[dict]:
    out = [{"role": "system", "content": "be nice"}] if system else []
    for k in range(n_turns):
        out += [{"role": "user", "content": f"q{k}{tag}"},
                {"role": "assistant", "content": f"a{k}{tag}"}]
    return out


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


GOOD = {
    "two": _msgs(2),
    "sys3": _msgs(3, system=True),
    "ten": _msgs(10),
}
BAD = {
    "one": _msgs(1),  # below min_user_turns
    "eleven": _msgs(11),  # above max_user_turns
    "ends_user": _msgs(2) + [{"role": "user", "content": "more?"}],
    "two_users": [{"role": "user", "content": "a"}] + _msgs(2),
    "starts_asst": [{"role": "assistant", "content": "hi"}] + _msgs(2),
    "blank": _msgs(1) + [{"role": "user", "content": "  "},
                         {"role": "assistant", "content": "x"}],
    "late_system": _msgs(1) + [{"role": "system", "content": "s"}] + _msgs(1),
    "tool": _msgs(1) + [{"role": "tool", "content": "t"}, {"role": "assistant", "content": "x"}],
    "no_messages": None,
}


@pytest.fixture
def dataset(tmp_path):
    recs = copy.deepcopy([{"conv_id": k, "messages": v} for k, v in {**GOOD, **BAD}.items()])
    recs[1]["messages"][1]["extra_key"] = "dropped"  # extra keys are not kept
    return _write(tmp_path / "convs.jsonl", recs)


# --- filtering ---


def test_only_well_formed_conversations_in_turn_bounds_are_kept(dataset):
    convs = load_conversations(dataset, n=len(GOOD), seed=0)
    assert {c.conv_id for c in convs} == set(GOOD)


def test_loaded_conversations_are_unassigned_and_normalised(dataset):
    convs = {c.conv_id: c for c in load_conversations(dataset, n=3, seed=0)}
    assert all(c.user_id == "" and c.org_id == "" for c in convs.values())
    assert convs["sys3"].messages == GOOD["sys3"]
    assert convs["sys3"].n_user_turns == 3
    assert all(set(m) == {"role", "content"} for c in convs.values() for m in c.messages)


def test_turn_bounds_are_configurable(dataset):
    ids = {c.conv_id for c in load_conversations(dataset, n=5, seed=0,
                                                  min_user_turns=1, max_user_turns=11)}
    # "blank", "tool" etc. stay excluded: bounds never rescue a malformed chat
    assert ids == {"two", "sys3", "ten", "one", "eleven"}
    with pytest.raises(ValueError, match="only 5 eligible"):
        load_conversations(dataset, n=6, seed=0, min_user_turns=1, max_user_turns=11)


def test_too_few_eligible_conversations_raises(dataset):
    with pytest.raises(ValueError, match="only 3 eligible"):
        load_conversations(dataset, n=4, seed=0)


@pytest.mark.parametrize("kw", [dict(n=0), dict(min_user_turns=0), dict(min_user_turns=5,
                                                                          max_user_turns=4)])
def test_bad_arguments_raise(dataset, kw):
    args = dict(n=1, seed=0) | kw
    with pytest.raises(ValueError):
        load_conversations(dataset, **args)


def test_malformed_lines_and_duplicate_ids_raise(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"conv_id": "a", "messages": []}\nnot json\n')
    with pytest.raises(ValueError, match=":2: not JSON"):
        load_conversations(p, n=1, seed=0)
    _write(p, [{"conv_id": "a", "messages": _msgs(2)}, {"conv_id": "a", "messages": _msgs(2)}])
    with pytest.raises(ValueError, match="duplicate"):
        load_conversations(p, n=1, seed=0)
    _write(p, [{"id": "a", "messages": _msgs(2)}])
    with pytest.raises(ValueError, match="conv_id"):
        load_conversations(p, n=1, seed=0)


# --- seeded sampling ---


@pytest.fixture
def big(tmp_path):
    return _write(tmp_path / "big.jsonl",
                  [{"conv_id": f"c{i}", "messages": _msgs(2, tag=str(i))} for i in range(50)])


def test_sampling_is_deterministic_for_a_seed(big):
    a = [c.conv_id for c in load_conversations(big, n=10, seed=7)]
    b = [c.conv_id for c in load_conversations(big, n=10, seed=7)]
    assert a == b and len(set(a)) == 10


def test_different_seeds_give_different_samples(big):
    a = [c.conv_id for c in load_conversations(big, n=10, seed=1)]
    b = [c.conv_id for c in load_conversations(big, n=10, seed=2)]
    assert a != b


def test_conversation_is_a_frozen_record():
    c = Conversation(conv_id="c", user_id="", org_id="", messages=_msgs(2))
    with pytest.raises(AttributeError):
        c.user_id = "u"  # type: ignore[misc]


# --- ShareGPT conversion ---


SHAREGPT = [
    {"id": "x1", "conversations": [{"from": "human", "value": "hi"},
                                   {"from": "gpt", "value": "hello"},
                                   {"from": "human", "value": "bye"},
                                   {"from": "gpt", "value": "ciao"}]},
    {"id": "x2", "conversations": [{"from": "system", "value": "s"},
                                   {"from": "human", "value": "q"},
                                   {"from": "chatgpt", "value": "a"}]},
    {"id": "x1", "conversations": [{"from": "human", "value": "dup id"},
                                   {"from": "gpt", "value": "ok"}]},
    {"id": "x3", "conversations": [{"from": "bing", "value": "?"}]},  # unknown speaker
    {"id": "x4"},  # no conversation list
]


def test_convert_record_maps_speakers_to_roles():
    assert convert_record(SHAREGPT[1]) == [{"role": "system", "content": "s"},
                                           {"role": "user", "content": "q"},
                                           {"role": "assistant", "content": "a"}]
    assert convert_record(SHAREGPT[3]) is None
    assert convert_record(SHAREGPT[4]) is None


@pytest.mark.parametrize("as_jsonl", [False, True])
def test_convert_writes_loadable_normalised_jsonl(tmp_path, as_jsonl):
    src = tmp_path / ("in.jsonl" if as_jsonl else "in.json")
    if as_jsonl:
        _write(src, SHAREGPT)
    else:
        src.write_text(json.dumps(SHAREGPT))
    dst = tmp_path / "out" / "norm.jsonl"
    assert convert(src, dst) == (3, 2)
    recs = [json.loads(line) for line in dst.read_text().splitlines()]
    assert [r["conv_id"] for r in recs] == ["x1", "x2", "x1#2"]
    # the loader applies the shape filters: only x1 has two user turns
    (conv,) = load_conversations(dst, n=1, seed=0)
    assert conv.conv_id == "x1" and conv.n_user_turns == 2


def test_convert_cli(tmp_path, capsys):
    src = tmp_path / "in.json"
    src.write_text(json.dumps(SHAREGPT))
    assert main([str(src), str(tmp_path / "o.jsonl")]) == 0
    assert "wrote 3" in capsys.readouterr().out
