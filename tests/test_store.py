"""Tests for securekv.store (Phase T5): the server logs exactly the leakage."""

from __future__ import annotations

import base64
import os

import pytest

from securekv.store import MaliciousServer, Server
from securekv.viewlog import ViewEvent, ViewLogError, ViewLogWriter, read_view

T_A, T_B, T_C = (bytes([i]) * 32 for i in (0xA1, 0xB2, 0xC3))


@pytest.fixture
def view_path(tmp_path):
    return tmp_path / "view.jsonl"


@pytest.fixture
def server(view_path):
    with ViewLogWriter(view_path) as w:
        yield Server(w)


@pytest.fixture
def evil(view_path):
    with ViewLogWriter(view_path) as w:
        yield MaliciousServer(w)


def _events(server: Server, path) -> list[ViewEvent]:
    server.view.close()
    return list(read_view(path))


# --- label_id = opeq (D10) ---


def test_label_ids_follow_first_sight_order_and_are_stable(server, view_path):
    server.put(T_A, bytes(12), bytes(80), 0.0)
    server.put(T_B, bytes(12), bytes(80), 1.0)
    server.get(T_A, 2.0)
    server.put(T_C, bytes(12), bytes(80), 3.0)
    server.get(T_B, 4.0)
    assert [e.label_id for e in _events(server, view_path)] == [0, 1, 0, 2, 1]


def test_get_before_any_put_gets_an_id_and_misses(server, view_path):
    assert server.get(T_A, 0.0) is None
    (ev,) = _events(server, view_path)
    assert (ev.op, ev.label_id, ev.found) == ("get", 0, False)


def test_later_put_reuses_the_id_from_a_missed_get(server, view_path):
    server.get(T_A, 0.0)
    server.put(T_A, b"n" * 12, b"c" * 80, 1.0)
    assert server.get(T_A, 2.0) == (b"n" * 12, b"c" * 80)
    evs = _events(server, view_path)
    assert [(e.op, e.label_id, e.found) for e in evs] == [
        ("get", 0, False), ("put", 0, None), ("get", 0, True)
    ]


# --- what each event carries ---


@pytest.mark.parametrize("n", [16, 80, 1000])
def test_logged_size_is_ciphertext_length(server, view_path, n):
    # D12: size = len(ct) as stored, i.e. |v| + 16
    server.put(T_A, bytes(12), bytes(n), 0.0)
    (ev,) = _events(server, view_path)
    assert ev.size == n


def test_seq_and_time_are_logged_in_order(server, view_path):
    server.get(T_A, 0.5)
    server.put(T_A, bytes(12), bytes(80), 0.75)
    evs = _events(server, view_path)
    assert [(e.seq, e.t) for e in evs] == [(0, 0.5), (1, 0.75)]


def test_view_contains_no_token_nonce_or_ciphertext(server, view_path):
    # CLAUDE.md §4.1 / Theorem 3: the view is the leakage and nothing else
    secrets = []
    for i in range(5):
        tok, nonce, ct = os.urandom(32), os.urandom(12), os.urandom(80)
        secrets += [tok, nonce, ct]
        server.get(tok, float(i))
        server.put(tok, nonce, ct, float(i) + 0.5)
        server.get(tok, float(i) + 0.75)
    server.view.close()
    raw = view_path.read_bytes()
    text = raw.decode("utf-8").lower()
    for s in secrets:
        assert s not in raw
        assert s.hex() not in text
        assert base64.b64encode(s).decode().lower() not in text


def test_every_logged_record_passes_read_view(server, view_path):
    for i, tok in enumerate((T_A, T_B, T_A, T_C)):
        server.get(tok, float(i))
        server.put(tok, bytes(12), bytes(64 + 16), float(i))
    evs = _events(server, view_path)
    assert len(evs) == 8
    assert [e.seq for e in evs] == list(range(8))


# --- dictionary behaviour ---


def test_get_returns_the_stored_record(server):
    server.put(T_A, b"n" * 12, b"c" * 80, 0.0)
    assert server.get(T_A, 0.0) == (b"n" * 12, b"c" * 80)
    assert server.get(T_B, 0.0) is None


def test_put_overwrites_and_n_records_counts_distinct_tokens(server):
    assert server.n_records == 0
    server.put(T_A, b"1" * 12, b"x" * 80, 0.0)
    server.put(T_A, b"2" * 12, b"y" * 80, 1.0)
    server.put(T_B, b"3" * 12, b"z" * 80, 2.0)
    server.get(T_C, 3.0)  # a miss stores nothing
    assert server.n_records == 2
    assert server.get(T_A, 4.0) == (b"2" * 12, b"y" * 80)


def test_rejected_log_write_leaves_the_server_unchanged(server, view_path):
    server.put(T_A, bytes(12), bytes(80), 5.0)
    with pytest.raises(ViewLogError, match="backwards"):
        server.put(T_B, bytes(12), bytes(80), 4.0)
    assert server.n_records == 1
    server.put(T_C, bytes(12), bytes(80), 6.0)
    # T_B never got an id, so T_C is the second label seen
    assert [e.label_id for e in _events(server, view_path)] == [0, 1]


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.put("tok", bytes(12), bytes(80), 0.0),
        lambda s: s.put(T_A, bytearray(12), bytes(80), 0.0),
        lambda s: s.put(T_A, bytes(12), None, 0.0),
        lambda s: s.put(T_A, bytes(12), bytes(80), float("inf")),
        lambda s: s.get(T_A.hex(), 0.0),
        lambda s: s.get(T_A, True),
    ],
)
def test_bad_arguments_raise(server, call):
    with pytest.raises(ValueError):
        call(server)


# --- the malicious server (Theorem 4, Corollary 5) ---


def test_swap_exchanges_records(evil):
    evil.put(T_A, b"a" * 12, b"A" * 80, 0.0)
    evil.put(T_B, b"b" * 12, b"B" * 80, 0.0)
    evil.swap(T_A, T_B)
    assert evil.get(T_A, 1.0) == (b"b" * 12, b"B" * 80)
    assert evil.get(T_B, 1.0) == (b"a" * 12, b"A" * 80)


def test_copy_duplicates_a_record_under_another_token(evil):
    evil.put(T_A, b"a" * 12, b"A" * 80, 0.0)
    evil.copy(T_A, T_C)
    assert evil.get(T_C, 1.0) == evil.get(T_A, 1.0) == (b"a" * 12, b"A" * 80)
    assert evil.n_records == 2


def test_tampering_is_not_logged(evil, view_path):
    evil.put(T_A, bytes(12), bytes(80), 0.0)
    evil.put(T_B, bytes(12), bytes(80), 0.0)
    evil.swap(T_A, T_B)
    evil.copy(T_A, T_C)
    assert evil.view.next_seq == 2
    # the copied-to token is still unseen by the view: first sight gives a new id
    evil.get(T_C, 1.0)
    assert _events(evil, view_path)[-1].label_id == 2


def test_tampering_with_missing_records_raises(evil):
    evil.put(T_A, bytes(12), bytes(80), 0.0)
    with pytest.raises(ValueError, match="token_b"):
        evil.swap(T_A, T_B)
    with pytest.raises(ValueError, match="src"):
        evil.copy(T_B, T_A)
