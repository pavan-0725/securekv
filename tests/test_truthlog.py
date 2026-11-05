"""Tests for securekv.truthlog (Phase T2)."""

from __future__ import annotations

import json

import pytest

from securekv.truthlog import TruthLogError, TruthLogWriter, TruthRecord, read_truth


def _rec(**kw):
    # |x| = 40, |y| = 30, B = 16: p = 2, total = 4, empty cache -> 5 events (plan T7)
    base = dict(request_id=0, conv_id="c0", turn=0, domain="u0", arrival_t=1.0,
                prompt_tokens=40, output_tokens=30, prompt_blocks=2, decode_blocks=2,
                hits=0, seq_start=0, seq_end=4)
    base.update(kw)
    return TruthRecord(**base)


def test_round_trip_through_a_file(tmp_path):
    p = tmp_path / "truth.jsonl"
    recs = [_rec(), _rec(request_id=1, seq_start=None, seq_end=None, prompt_tokens=5,
                         prompt_blocks=0, decode_blocks=0, output_tokens=3,
                         extra={"start_t": 2.0})]
    with TruthLogWriter(p) as w:
        for r in recs:
            w.write(r)
    assert list(read_truth(p)) == recs


def test_defaults():
    r = _rec()
    assert r.prefix_ok is True and r.extra == {}


def test_seq_range_is_inclusive():
    # D18: seq_end is the last event's seq, so a 5-event request spans 0..4
    assert _rec().n_events == 5
    assert _rec(seq_start=None, seq_end=None).n_events == 0


@pytest.mark.parametrize(
    "kw",
    [
        dict(hits=3),  # more hits than prompt blocks
        dict(seq_start=0, seq_end=None),
        dict(seq_start=5, seq_end=4),
        dict(prompt_tokens=-1),
        dict(turn=True),
        dict(arrival_t=float("nan")),
        dict(prefix_ok="yes"),
        dict(extra=[1]),
    ],
)
def test_invalid_records_are_rejected(kw):
    with pytest.raises(TruthLogError):
        _rec(**kw)


def test_non_json_extra_is_rejected_on_write(tmp_path):
    with TruthLogWriter(tmp_path / "t.jsonl") as w:
        with pytest.raises(TruthLogError, match="serialisable"):
            w.write(_rec(extra={"x": object()}))


def test_read_truth_rejects_missing_and_extra_keys(tmp_path):
    p = tmp_path / "t.jsonl"
    d = json.loads(_rec().to_json())
    del d["hits"]
    p.write_text(json.dumps(d) + "\n")
    with pytest.raises(TruthLogError, match=":1:"):
        list(read_truth(p))
    d = json.loads(_rec().to_json())
    d["label"] = "x"
    p.write_text(json.dumps(d) + "\n")
    with pytest.raises(TruthLogError, match=":1:"):
        list(read_truth(p))


def test_closed_writer_refuses_writes(tmp_path):
    w = TruthLogWriter(tmp_path / "t.jsonl")
    w.close()
    with pytest.raises(TruthLogError, match="closed"):
        w.write(_rec())
