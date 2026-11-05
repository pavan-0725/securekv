"""Tests for securekv.protocol (Phase T7): Proposal §4.2, checked by hand."""

from __future__ import annotations

import os
import random

import pytest

from securekv.client import Client
from securekv.params import RunConfig, TimingConfig
from securekv.protocol import Request, serve_request
from securekv.store import Server
from securekv.viewlog import ViewEvent, ViewLogWriter, read_view

B = 16
PF, DC = 0.0002, 0.03  # default per-token prefill / decode latency


def _cfg(**kw) -> RunConfig:
    # jitter 0 by default so every timestamp can be computed by hand
    timing = kw.pop("timing", TimingConfig(jitter=0.0))
    return RunConfig(name="t", model_id="m", tokenizer_name="tok", block_size=B,
                     timing=timing, **kw)


def _toks(n: int, seed: int) -> tuple[int, ...]:
    rng = random.Random(seed)
    return tuple(rng.randrange(150_000) for _ in range(n))


def _req(x, y, *, rid=0, conv="c0", turn=0, domain="u0", arrival=0.0) -> Request:
    return Request(request_id=rid, conv_id=conv, turn=turn, domain=domain,
                   x=tuple(x), y=tuple(y), arrival_t=arrival)


class Harness:
    """A client on a fresh server and view file, with a seeded rng."""

    def __init__(self, path, cfg: RunConfig, seed: int = 0, k1=None, k2=None):
        self.path = path
        self.cfg = cfg
        self.writer = ViewLogWriter(path)
        self.client = Client.create(cfg.label_scheme, Server(self.writer), k1=k1, k2=k2)
        self.rng = random.Random(seed)
        self.busy = 0.0
        self._read = 0

    def serve(self, req: Request):
        """Serve at max(arrival, busy) like the serial scheduler; return (truth, new events)."""
        truth, end = serve_request(self.client, req, self.cfg,
                                   max(req.arrival_t, self.busy), self.rng)
        self.busy = end
        self.writer._f.flush()
        evs = list(read_view(self.path))
        new, self._read = evs[self._read:], len(evs)
        return truth, new

    def close(self):
        self.writer.close()


@pytest.fixture
def h(tmp_path):
    hn = Harness(tmp_path / "view.jsonl", _cfg())
    yield hn
    hn.close()


def _shape(evs: list[ViewEvent]):
    return [(e.op, e.label_id, e.found) for e in evs]


X1, Y1 = _toks(40, 1), _toks(30, 2)


# --- the hand-checked cases (plan §6, T7) ---


def test_first_request_on_empty_cache(h):
    # |x|=40, |y|=30, B=16: p=2, total=4 -> 1 Get (miss), 2 prefill Puts, 2 decode Puts
    truth, evs = h.serve(_req(X1, Y1))
    assert _shape(evs) == [("get", 0, False), ("put", 0, None), ("put", 1, None),
                           ("put", 2, None), ("put", 3, None)]
    t_pf = 0.0 + PF * 40
    t_end = t_pf + DC * 30
    assert [e.t for e in evs] == [0.0, t_pf, t_pf, t_end, t_end]
    assert (truth.hits, truth.prompt_blocks, truth.decode_blocks) == (0, 2, 2)
    assert (truth.seq_start, truth.seq_end) == (0, 4)


def test_same_request_again_hits_everything_and_reputs_decode(h):
    h.serve(_req(X1, Y1))
    truth, evs = h.serve(_req(X1, Y1, rid=1, arrival=100.0))
    # 2 Gets, both hit, no miss Get; no prefill; decode Puts reuse ids 2, 3 (D17)
    assert _shape(evs) == [("get", 0, True), ("get", 1, True),
                           ("put", 2, None), ("put", 3, None)]
    assert truth.hits == 2
    t_pf = 100.0 + PF * (40 - 2 * B)  # only the 8-token partial block is prefilled
    assert [e.t for e in evs] == [100.0, 100.0, t_pf + DC * 30, t_pf + DC * 30]


def test_second_turn_reuses_prompt_and_output_blocks(h):
    h.serve(_req(X1, Y1))
    x2 = X1 + Y1 + _toks(20, 3)  # |x2| = 90, p2 = 5
    y2 = _toks(6, 4)  # |x2| + |y2| = 96 -> total = 6, one decode block
    truth, evs = h.serve(_req(x2, y2, rid=1, turn=1, arrival=50.0))
    # Gets hit blocks 1-4 (prompt and output of turn 1), miss block 5
    assert _shape(evs) == [("get", 0, True), ("get", 1, True), ("get", 2, True),
                           ("get", 3, True), ("get", 4, False),
                           ("put", 4, None), ("put", 5, None)]
    assert (truth.hits, truth.prompt_blocks, truth.decode_blocks) == (4, 5, 1)


def test_prompt_shorter_than_a_block_issues_no_gets_or_prefill(h):
    # |x| < B and |x| + |y| < B: invisible to the server
    truth, evs = h.serve(_req(_toks(10, 5), _toks(3, 6)))
    assert evs == []
    assert (truth.seq_start, truth.seq_end, truth.prompt_blocks, truth.decode_blocks) == (
        None, None, 0, 0)


def test_short_prompt_with_long_output_has_decode_puts_only(h):
    # |x| = 10 < B, |x| + |y| = 40 -> total = 2 decode blocks, no Gets, no prefill
    truth, evs = h.serve(_req(_toks(10, 5), _toks(30, 6)))
    assert _shape(evs) == [("put", 0, None), ("put", 1, None)]
    assert evs[0].t == evs[1].t == PF * 10 + DC * 30
    assert (truth.hits, truth.prompt_blocks, truth.decode_blocks) == (0, 0, 2)


@pytest.mark.parametrize("nx,ny", [(0, 0), (15, 0), (16, 0), (16, 16), (47, 1), (48, 47),
                                   (100, 300), (33, 31)])
def test_block_counts_match_the_formulas_and_events_are_ordered(h, nx, ny):
    truth, evs = h.serve(_req(_toks(nx, 7), _toks(ny, 8)))
    assert truth.prompt_blocks == nx // B
    assert truth.decode_blocks == (nx + ny) // B - nx // B
    assert truth.prompt_tokens == nx and truth.output_tokens == ny
    assert [e.seq for e in evs] == list(range(len(evs)))
    assert all(a.t <= b.t for a, b in zip(evs, evs[1:]))
    assert truth.n_events == len(evs)
    # empty cache: one Get if there is a prompt block, then every block is Put
    assert len(evs) == min(truth.prompt_blocks, 1) + (nx + ny) // B


def test_put_size_is_value_size_plus_tag(tmp_path):
    hn = Harness(tmp_path / "v.jsonl", _cfg(value_size=100))
    _, evs = hn.serve(_req(X1, Y1))
    hn.close()
    assert {e.size for e in evs if e.op == "put"} == {116}


def test_truth_record_carries_phase_times_and_metadata(h):
    req = Request(request_id=7, conv_id="c9", turn=3, domain="org-2", x=X1, y=Y1,
                  arrival_t=2.0, prefix_ok=False)
    truth, end = serve_request(h.client, req, h.cfg, 5.0, h.rng)
    assert (truth.request_id, truth.conv_id, truth.turn, truth.domain) == (7, "c9", 3, "org-2")
    assert truth.arrival_t == 2.0 and truth.prefix_ok is False
    assert truth.extra == {"start_t": 5.0, "t_prefill": 5.0 + PF * 40,
                           "end_t": 5.0 + PF * 40 + DC * 30}
    assert end == truth.extra["end_t"]


def test_other_domain_shares_nothing(h):
    # Corollary 5 at the protocol level: same tokens, other domain -> fresh labels, no hits
    h.serve(_req(X1, Y1, domain="org-1"))
    truth, evs = h.serve(_req(X1, Y1, rid=1, domain="org-2", arrival=10.0))
    assert truth.hits == 0
    assert evs[0].label_id == 4 and evs[0].found is False


def test_start_before_arrival_is_rejected(h):
    with pytest.raises(ValueError, match="before arrival"):
        serve_request(h.client, _req(X1, Y1, arrival=5.0), h.cfg, 4.0, h.rng)


def test_request_needs_tuples():
    with pytest.raises(ValueError, match="tuples"):
        Request(request_id=0, conv_id="c", turn=0, domain="d", x=[1], y=(), arrival_t=0.0)


# --- timing and jitter (D9) ---


def test_jitter_scales_latencies_within_bounds(tmp_path):
    hn = Harness(tmp_path / "v.jsonl", _cfg(timing=TimingConfig(jitter=0.1)), seed=3)
    truth, _ = hn.serve(_req(X1, Y1))
    hn.close()
    pf = truth.extra["t_prefill"] - truth.extra["start_t"]
    dc = truth.extra["end_t"] - truth.extra["t_prefill"]
    assert 0.9 * PF * 40 <= pf <= 1.1 * PF * 40 and pf != PF * 40
    assert 0.9 * DC * 30 <= dc <= 1.1 * DC * 30


def test_incremental_decode_puts_each_block_when_it_completes(tmp_path):
    cfg = _cfg(decode_store="incremental", timing=TimingConfig(jitter=0.1))
    hn = Harness(tmp_path / "v.jsonl", cfg, seed=5)
    truth, evs = hn.serve(_req(X1, _toks(100, 9)))  # total = 140 // 16 = 8, p = 2
    hn.close()
    dec = [e for e in evs if e.op == "put" and e.t > truth.extra["t_prefill"]]
    assert len(dec) == 6
    times = [e.t for e in dec]
    assert times == sorted(times)
    assert times[-1] <= truth.extra["end_t"]
    assert len(set(times)) > 1  # spread over generation, not one burst


def test_incremental_decode_without_jitter_matches_hand_times(tmp_path):
    hn = Harness(tmp_path / "v.jsonl", _cfg(decode_store="incremental"))
    truth, evs = hn.serve(_req(X1, Y1))  # blocks 3, 4 complete at 48 and 64 tokens
    hn.close()
    t_pf = truth.extra["t_prefill"]
    assert [e.t for e in evs[-2:]] == [t_pf + DC * (48 - 40), t_pf + DC * (64 - 40)]


# --- the view does not depend on the keys (plan §5, Theorem 3) ---


def _workload() -> list[Request]:
    """20 requests: shared system prompt, multi-turn conversations, 3 domains."""
    rng = random.Random(11)
    system = _toks(20, 100)  # shared first block in each domain
    reqs, t = [], 0.0
    hist = {}
    for i in range(20):
        conv = f"c{i % 6}"
        domain = f"u{i % 3}"
        prev = hist.get(conv, system)
        x = prev + _toks(rng.randrange(0, 60), 200 + i)
        y = _toks(rng.randrange(0, 50), 300 + i)
        hist[conv] = x + y
        t += rng.expovariate(1.0)
        reqs.append(Request(request_id=i, conv_id=conv, turn=i // 6, domain=domain,
                            x=x, y=y, arrival_t=t))
    return reqs


def _run(path, scheme: str, k1, k2) -> list:
    cfg = _cfg(label_scheme=scheme, timing=TimingConfig(jitter=0.1))
    hn = Harness(path, cfg, seed=42, k1=k1, k2=k2)
    truths = [hn.serve(r)[0] for r in _workload()]
    hn.close()
    return truths


def test_view_is_byte_identical_under_different_keys(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    ta = _run(a, "keyed", os.urandom(32), os.urandom(32))
    tb = _run(b, "keyed", os.urandom(32), os.urandom(32))
    assert a.read_bytes() == b.read_bytes()
    assert ta == tb
    # the workload really exercises caching: some hits, some misses
    assert any(t.hits for t in ta) and any(t.hits < t.prompt_blocks for t in ta)


def test_view_is_the_same_for_unkeyed_labels(tmp_path):
    # the view is a function of the leakage alone; label scheme does not enter it
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _run(a, "keyed", os.urandom(32), os.urandom(32))
    _run(b, "unkeyed", None, os.urandom(32))
    assert a.read_bytes() == b.read_bytes()


def test_truth_seq_ranges_partition_the_view(tmp_path):
    p = tmp_path / "v.jsonl"
    truths = _run(p, "keyed", None, None)
    covered = [s for t in truths if t.seq_start is not None
               for s in range(t.seq_start, t.seq_end + 1)]
    assert covered == list(range(len(list(read_view(p)))))
