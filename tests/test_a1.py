"""Tests for attack A1 (Phase T12): the T8 fixture, synthetic views, and a
property test on protocol-generated traffic. Tests may read ground truth;
the attack code under attacks/ may not (tests/test_attack_isolation.py)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from attacks.a1.a1_structure import main, run
from attacks.a1.count import block_lengths, fit_timing, timing_estimates
from attacks.a1.link import build_conversations, find_parents
from attacks.a1.segment import group_events, segment
from securekv.client import Client
from securekv.params import RunConfig, TimingConfig
from securekv.protocol import Request, serve_request
from securekv.store import Server
from securekv.truthlog import read_truth
from securekv.viewlog import ViewEvent, ViewLogWriter, read_view

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "a1_toy"
B = 16


@pytest.fixture(scope="module")
def toy():
    events = list(read_view(FIXTURE / "view.jsonl"))
    truths = list(read_truth(FIXTURE / "truth.jsonl"))
    reqs = segment(events)
    lengths = [block_lengths(r, B) for r in reqs]
    return events, truths, reqs, lengths


def _by_range(truths):
    return {(t.seq_start, t.seq_end): t for t in truths}


# --- the T8 fixture: cases designed to work ---


def test_fixture_segmentation_matches_truth_except_the_short_request(toy):
    _, truths, reqs, _ = toy
    inferred = [(r.seq_start, r.seq_end) for r in reqs]
    true = [(t.seq_start, t.seq_end) for t in truths]
    # the first six requests are recovered exactly
    assert inferred[:6] == true[:6]
    # A2 (no decode) and D (|x| < B, no Gets) merge: the designed ambiguity
    a2, d = truths[6], truths[7]
    assert (a2.conv_id, d.conv_id) == ("A", "D")
    assert inferred[6:] == [(a2.seq_start, d.seq_end)]


def test_fixture_block_counts_are_exact_where_segmentation_is(toy):
    _, truths, reqs, lengths = toy
    by_range = _by_range(truths)
    exact = [(r, n) for r, n in zip(reqs, lengths) if (r.seq_start, r.seq_end) in by_range]
    assert len(exact) == 6
    for r, n in exact:
        t = by_range[(r.seq_start, r.seq_end)]
        assert (n.h, n.p, n.o) == (t.hits, t.prompt_blocks, t.decode_blocks)


def test_fixture_intervals_cover_true_lengths(toy):
    # Proposition 1 item 1: if this fails, the protocol or the theory has a bug
    _, truths, reqs, lengths = toy
    by_range = _by_range(truths)
    for r, n in zip(reqs, lengths):
        t = by_range.get((r.seq_start, r.seq_end))
        if t is not None:
            assert n.x_lo <= t.prompt_tokens <= n.x_hi
            assert n.y_lo <= t.output_tokens <= n.y_hi


def test_fixture_short_request_failure_is_visible(toy):
    _, truths, reqs, lengths = toy
    a2, d = truths[6], truths[7]
    merged = lengths[6]
    # A2 is credited with D's two decode blocks; D itself is not recovered
    assert (merged.p, merged.o) == (a2.prompt_blocks, d.decode_blocks)
    assert a2.decode_blocks == 0
    assert all(r.seq_start != d.seq_start for r in reqs)


def test_fixture_links_follow_conversations(toy):
    _, _, reqs, _ = toy
    parents = find_parents(reqs)
    # A1 <- A0, B1 <- B0, C1 <- C0, A2 <- A1 (service order A0 B0 C0 A1 B1 C1 A2)
    assert parents == [None, None, None, 0, 1, 2, 3]


def test_fixture_shared_system_block_is_not_a_link(toy):
    # B0 and C0 hit only the SYS block, created by A0, whose last label is later
    _, _, reqs, _ = toy
    for i in (1, 2):
        hits = [lid for lid, f in reqs[i].gets if f]
        assert hits == [0]
    assert find_parents(reqs)[1:3] == [None, None]


def test_fixture_conversations_and_turns(toy):
    _, _, reqs, lengths = toy
    convs, turn, conv_of = build_conversations(find_parents(reqs))
    assert sorted(c.requests for c in convs) == [[0, 3, 6], [1, 4], [2, 5]]
    assert turn == [0, 0, 0, 1, 1, 1, 2]
    assert conv_of[6] == conv_of[0] and not any(c.branching for c in convs)


def test_fixture_timing_estimates_stay_in_intervals_and_beat_midpoints_for_x(toy):
    _, truths, reqs, lengths = toy
    fit = fit_timing(reqs, lengths, B)
    assert fit.prefill_s_per_token == pytest.approx(0.0002, rel=0.1)
    by_range = _by_range(truths)
    err_t, err_mid = [], []
    for r, n in zip(reqs, lengths):
        x_t, y_t = timing_estimates(r, n, fit, B)
        for v, lo, hi in ((x_t, n.x_lo, n.x_hi), (y_t, n.y_lo, n.y_hi)):
            assert v is None or lo <= v <= hi
        t = by_range.get((r.seq_start, r.seq_end))
        if t is not None and x_t is not None:
            err_t.append(abs(x_t - t.prompt_tokens))
            err_mid.append(abs(n.x_mid - t.prompt_tokens))
    assert len(err_t) == 4
    assert sum(err_t) < sum(err_mid)


def test_cli_writes_outputs_for_the_fixture(tmp_path, capsys):
    assert main([str(FIXTURE / "view.jsonl"), str(tmp_path), "--block-size", "16"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert (meta["n_events"], meta["n_requests"], meta["n_conversations"],
            meta["n_links"]) == (49, 7, 3, 4)
    reqs = [json.loads(line) for line in (tmp_path / "a1_requests.jsonl").read_text()
            .splitlines()]
    assert [r["parent"] for r in reqs] == [None, None, None, 0, 1, 2, 3]
    convs = [json.loads(line) for line in (tmp_path / "a1_conversations.jsonl").read_text()
             .splitlines()]
    a = next(c for c in convs if c["requests"] == [0, 3, 6])
    # A1's prompt = A0's 4 blocks + 1 new; A2 adds no new full block
    assert a["turns"] == [[2, 2], [5, 3], [8, 2]] and a["new_user_blocks"] == [1, 0]


# --- synthetic views: rules and failure modes ---


def _ev(seq, t, op, lid, x):
    return (ViewEvent.put(seq, t, lid, 80) if op == "put" else ViewEvent.get(seq, t, lid, x))


def _view(spec):
    """spec: [(t, op, label_id, found_or_None)] -> events with consecutive seqs."""
    return [_ev(i, t, op, lid, f) for i, (t, op, lid, f) in enumerate(spec)]


def test_group_events_splits_on_op_and_time():
    evs = _view([(0, "get", 0, False), (1, "put", 0, None), (1, "put", 1, None),
                 (2, "put", 2, None), (2, "get", 0, True)])
    assert [len(g) for g in group_events(evs)] == [1, 2, 1, 1]


def test_puts_at_log_start_are_a_short_request():
    reqs = segment(_view([(1, "put", 0, None), (1, "put", 1, None), (2, "get", 0, True)]))
    assert [(r.gets, r.prefill, r.decode) for r in reqs] == [
        ([], [], [0, 1]), ([(0, True)], [], [])]


def test_all_hit_request_takes_the_next_put_group_as_decode():
    reqs = segment(_view([(0, "get", 0, True), (0, "get", 1, True), (3, "put", 2, None),
                          (5, "put", 3, None)]))
    # the second Put group cannot belong to the same request in "end" mode
    assert [(r.prefill, r.decode) for r in reqs] == [([], [2]), ([], [3])]


def test_incremental_mode_collects_every_put_group_until_the_next_get():
    spec = [(0, "get", 0, False), (1, "put", 0, None), (2, "put", 1, None),
            (3, "put", 2, None), (4, "get", 0, True)]
    (r0, r1) = segment(_view(spec), decode_store="incremental")
    assert (r0.prefill, r0.decode, r0.t_decode) == ([0], [1, 2], 3)
    assert r1.gets == [(0, True)]
    assert [(r.decode) for r in segment(_view(spec))] == [[1], [2], []]


def test_unknown_decode_store_raises():
    with pytest.raises(ValueError, match="decode_store"):
        segment([], decode_store="never")


def test_turn_that_created_nothing_cannot_be_a_parent():
    # r0 creates 0,1; r1 hits both and creates nothing; r2 hits both + misses.
    # r2 links to r0, past r1, so r0 gets two children: reported as branching
    spec = [(0, "get", 0, False), (1, "put", 0, None), (1, "put", 1, None),
            (2, "get", 0, True), (2, "get", 1, True),
            (3, "get", 0, True), (3, "get", 1, True), (3, "get", 2, False),
            (4, "put", 2, None)]
    parents = find_parents(segment(_view(spec)))
    assert parents == [None, 0, 0]
    convs, turn, _ = build_conversations(parents)
    assert convs[0].branching and turn == [0, 1, 1]


def test_identical_openings_without_decode_give_a_false_link():
    # two different conversations with the same first prompt (and no decode
    # block) are indistinguishable from a second turn: the expected false link
    spec = [(0, "get", 0, False), (1, "put", 0, None),
            (5, "get", 0, True)]
    assert find_parents(segment(_view(spec))) == [None, 0]


def test_decode_reput_of_existing_label_creates_nothing():
    # D17: a repeated request re-Puts its decode labels; creator stays the first
    spec = [(0, "get", 0, False), (1, "put", 0, None), (2, "put", 1, None),
            (3, "get", 0, True), (4, "put", 1, None),
            (5, "get", 0, True), (5, "get", 1, True), (5, "get", 2, False),
            (6, "put", 2, None)]
    assert find_parents(segment(_view(spec))) == [None, None, 0]


def test_block_lengths_formulas():
    (r,) = segment(_view([(0, "get", 0, True), (0, "get", 1, False), (1, "put", 1, None),
                          (1, "put", 2, None), (2, "put", 3, None)]))
    n = block_lengths(r, B)
    assert (n.h, n.p, n.o) == (1, 3, 1)
    assert (n.x_lo, n.x_hi, n.y_lo, n.y_hi) == (48, 63, 1, 31)
    with pytest.raises(ValueError):
        block_lengths(r, 0)


# --- property test: Proposition 1 on protocol-generated traffic ---


def _traffic(path: Path, decode_store: str, seed: int):
    """Interleaved multi-turn conversations; every |x| >= B and |y| >= B, so
    every request has Gets and creates a decode block (no known failure mode)."""
    rng = random.Random(seed)
    cfg = RunConfig(name="p", model_id="m", tokenizer_name="t", block_size=B,
                    granularity="global", decode_store=decode_store,
                    timing=TimingConfig(jitter=0.1))
    system = tuple(range(1, 21))  # shared, 20 tokens
    convs = {f"c{i}": system for i in range(6)}
    queue = sorted((rng.uniform(0, 30), c, 0) for c in convs)
    truths = []
    with ViewLogWriter(path) as w:
        client = Client.create("keyed", Server(w))
        busy, jit_rng, base = 0.0, random.Random(seed + 1), 1000
        while queue:
            arrival, conv, k = queue.pop(0)
            x = convs[conv] + tuple(range(base, base + rng.randrange(1, 40)))
            y = tuple(range(base + 100, base + 100 + rng.randrange(B, 70)))
            base += 1000
            req = Request(request_id=len(truths), conv_id=conv, turn=k, domain="global",
                          x=x, y=y, arrival_t=arrival)
            truth, busy = serve_request(client, req, cfg, max(arrival, busy), jit_rng)
            truths.append(truth)
            convs[conv] = x + y
            if k < 3:
                queue.append((busy + rng.expovariate(0.2), conv, k + 1))
                queue.sort()
    return truths


@pytest.mark.parametrize("decode_store", ["end", "incremental"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_proposition1_structure_is_recovered_exactly(tmp_path, decode_store, seed):
    truths = _traffic(tmp_path / "view.jsonl", decode_store, seed)
    reqs = segment(list(read_view(tmp_path / "view.jsonl")), decode_store)
    # segmentation exact
    assert [(r.seq_start, r.seq_end) for r in reqs] == [(t.seq_start, t.seq_end)
                                                         for t in truths]
    for r, t in zip(reqs, truths):
        n = block_lengths(r, B)
        # counts exact and intervals cover (Proposition 1 item 1)
        assert (n.h, n.p, n.o) == (t.hits, t.prompt_blocks, t.decode_blocks)
        assert n.x_lo <= t.prompt_tokens <= n.x_hi
        assert n.y_lo <= t.output_tokens <= n.y_hi
    # links exact (item 2): parent = the same conversation's previous turn
    prev = {}
    expected = []
    for t in truths:
        expected.append(prev.get(t.conv_id))
        prev[t.conv_id] = t.request_id
    assert find_parents(reqs) == expected


def test_run_writes_three_files(tmp_path):
    truths = _traffic(tmp_path / "view.jsonl", "end", 5)
    meta = run(tmp_path / "view.jsonl", tmp_path / "out", B)
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "a1_requests.jsonl", "a1_conversations.jsonl", "a1_meta.json"}
    assert meta["n_requests"] == len(truths) and meta["n_conversations"] == 6
