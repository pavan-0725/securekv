"""Tests for securekv.viewlog (Phase T2): the view is exactly the leakage."""

from __future__ import annotations

import json

import pytest

from securekv.viewlog import ViewEvent, ViewLogError, ViewLogWriter, read_view


def _write(path, events):
    with ViewLogWriter(path) as w:
        for ev in events:
            w.write(ev)


def test_put_and_get_round_trip_through_a_file(tmp_path):
    p = tmp_path / "view.jsonl"
    events = [ViewEvent.get(0, 1.0, 0, False), ViewEvent.put(1, 1.5, 0, 80),
              ViewEvent.get(2, 2.0, 0, True)]
    _write(p, events)
    assert list(read_view(p)) == events


def test_records_carry_only_leakage_fields(tmp_path):
    # Proposal §6.1: L_Put = (put, opeq, |v|), L_Get = (get, opeq); plus seq, t, found
    p = tmp_path / "view.jsonl"
    _write(p, [ViewEvent.put(0, 0.0, 0, 80), ViewEvent.get(1, 0.0, 0, True)])
    put, get = (json.loads(line) for line in p.read_text().splitlines())
    assert set(put) == {"seq", "t", "op", "label_id", "size"}
    assert set(get) == {"seq", "t", "op", "label_id", "found"}


def test_serialisation_is_deterministic():
    # same leakage -> same bytes; needed for the key-independence test (plan §5)
    a = ViewEvent.put(3, 2.5, 7, 80).to_json()
    assert a == ViewEvent.put(3, 2.5, 7, 80).to_json()
    assert a == '{"seq":3,"t":2.5,"op":"put","label_id":7,"size":80}'


def test_writer_tracks_next_seq(tmp_path):
    with ViewLogWriter(tmp_path / "v.jsonl") as w:
        assert w.next_seq == 0
        w.write(ViewEvent.get(0, 0.0, 0, False))
        assert w.next_seq == 1


def test_writer_rejects_wrong_seq(tmp_path):
    with ViewLogWriter(tmp_path / "v.jsonl") as w:
        with pytest.raises(ViewLogError, match="expected seq 0"):
            w.write(ViewEvent.get(1, 0.0, 0, False))


def test_writer_rejects_time_going_backwards(tmp_path):
    with ViewLogWriter(tmp_path / "v.jsonl") as w:
        w.write(ViewEvent.get(0, 5.0, 0, False))
        with pytest.raises(ViewLogError, match="backwards"):
            w.write(ViewEvent.put(1, 4.0, 0, 80))


def test_closed_writer_refuses_writes(tmp_path):
    w = ViewLogWriter(tmp_path / "v.jsonl")
    w.close()
    w.close()
    with pytest.raises(ViewLogError, match="closed"):
        w.write(ViewEvent.get(0, 0.0, 0, False))


@pytest.mark.parametrize(
    "kw",
    [
        dict(op="put", label_id=0),  # put without size
        dict(op="get", label_id=0),  # get without found
        dict(op="put", label_id=0, size=80, found=True),
        dict(op="get", label_id=0, found=True, size=80),
        dict(op="delete", label_id=0),
        dict(op="get", label_id=-1, found=True),
        dict(op="get", label_id=True, found=True),
    ],
)
def test_malformed_events_are_rejected(kw):
    with pytest.raises(ViewLogError):
        ViewEvent(seq=0, t=0.0, **kw)


@pytest.mark.parametrize(
    "line",
    [
        '{"seq":0,"t":0.0,"op":"put","label_id":0,"size":80,"token":"ab"}',  # extra field
        '{"seq":0,"t":0.0,"op":"get","label_id":0}',  # missing found
        '{"seq":0,"t":0.0,"op":"get","label_id":0,"found":1}',  # found not bool
        "not json",
        "[1, 2]",
    ],
)
def test_read_view_rejects_schema_violations(tmp_path, line):
    # an extra field (e.g. a token) would put non-leakage into the view (CLAUDE.md §4.1)
    p = tmp_path / "v.jsonl"
    p.write_text(line + "\n")
    with pytest.raises(ViewLogError, match=":1:"):
        list(read_view(p))


def test_read_view_rejects_seq_gaps_and_time_reversal(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text(ViewEvent.get(0, 0.0, 0, False).to_json() + "\n"
                 + ViewEvent.get(2, 1.0, 0, False).to_json() + "\n")
    with pytest.raises(ViewLogError, match="expected seq 1"):
        list(read_view(p))
    p.write_text(ViewEvent.get(0, 2.0, 0, False).to_json() + "\n"
                 + ViewEvent.get(1, 1.0, 0, False).to_json() + "\n")
    with pytest.raises(ViewLogError, match="backwards"):
        list(read_view(p))


def test_integer_timestamps_are_read_as_floats(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text('{"seq":0,"t":3,"op":"get","label_id":0,"found":false}\n')
    (ev,) = read_view(p)
    assert ev.t == 3.0 and isinstance(ev.t, float)
