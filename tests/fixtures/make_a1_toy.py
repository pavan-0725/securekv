"""Generate the tiny ground-truthed A1 fixture with the real protocol (Phase T8).

Implements: a hand-designed instance of Proposal §4.2 traffic whose leakage
(§6.1, Proposition 1) can be checked block by block; the development and
regression target for attack A1 (§8.2) before real traces exist.
Role: run `python tests/fixtures/make_a1_toy.py` to (re)write
tests/fixtures/a1_toy/{view,truth}.jsonl; `--check` regenerates into a temp
dir and fails if the committed files differ. T12/T13 tests read the output.
Public API: build_requests, generate, main.
Decisions applied: D4, D5, D7, D8, D9, D17, D18.

Design (B = 16, one global domain, so all conversations share cache entries).
SYS is a 16-token system prompt: exactly one block, shared by conversations
A, B, C. Lengths are |x| and |y| in tokens; p = |x| // B, o = decode blocks.

  service  request  arrival  |x|  |y|   p  o  what it exercises
  0        A turn0     0.0    36   30   2  2  first request: misses on an empty cache
  1        B turn0     5.0    56   25   3  2  hits SYS only (deepest hit = shared block)
  2        C turn0    12.0    24   50   1  3  ALL Gets hit (h = p = 1), no prefill;
                                              deepest hit is SYS -> must NOT link to A0
  3        A turn1    40.0    91   40   5  3  reuses A0's prompt+output (4 hits), miss
  4        B turn1    48.0    86   30   5  2  new content 5 tokens < B: all 5 Gets hit,
                                              no prefill, decode only
  5        C turn1    60.0   104   20   6  1  reuses C0's 4 blocks, miss on block 5
  6        A turn2    90.0   141    2   8  0  new content 10 < B: all hit, no prefill,
                                              and NO decode block
  7        D turn0    91.0    10   30   0  2  |x| < B: no Gets; its decode Puts follow
                                              A2's Gets directly and are expected to be
                                              mis-attached to A2 (plan T12 ambiguity)

Each turn k+1 has x_{k+1} = x_k || y_k || new user tokens, so it reuses every
cached block of turn k (Proposal §8.2). D is a fourth, single-turn request
without the system prompt: a request with |x| < B cannot also start with the
16-token SYS block.
"""

from __future__ import annotations

import argparse
import filecmp
import random
import sys
import tempfile
from pathlib import Path

from securekv.client import Client
from securekv.params import RunConfig
from securekv.protocol import Request, serve_request
from securekv.store import Server
from securekv.truthlog import TruthLogWriter, TruthRecord, read_truth
from securekv.viewlog import ViewLogWriter

OUT_DIR = Path(__file__).resolve().parent / "a1_toy"
B = 16
SEED = 0
# Fixed keys only for full reproducibility of the run; the view would be
# byte-identical under any keys (tests/test_protocol.py, Theorem 3)
K1 = bytes(range(32))
K2 = bytes(range(32, 64))

CFG = RunConfig(
    name="a1_toy",
    model_id="toy-model",
    tokenizer_name="none",
    block_size=B,
    granularity="global",  # D7: one domain, so the SYS block is shared
)


def _toks(start: int, n: int) -> tuple[int, ...]:
    """n consecutive token ids from `start`; disjoint ranges keep turns distinct."""
    return tuple(range(start, start + n))


# --- the hand-picked token lists ---

SYS = _toks(100, 16)  # exactly one block (see table above)

# conversation id -> list of (arrival_t, new user tokens, output tokens) per turn
_TURNS: dict[str, list[tuple[float, tuple[int, ...], tuple[int, ...]]]] = {
    "A": [(0.0, _toks(2000, 20), _toks(2100, 30)),
          (40.0, _toks(2200, 25), _toks(2300, 40)),
          (90.0, _toks(2400, 10), _toks(2500, 2))],
    "B": [(5.0, _toks(3000, 40), _toks(3100, 25)),
          (48.0, _toks(3200, 5), _toks(3300, 30))],
    "C": [(12.0, _toks(4000, 8), _toks(4100, 50)),
          (60.0, _toks(4200, 30), _toks(4300, 20))],
}
# D: one turn, no system prompt, |x| = 10 < B
_SHORT = ("D", 91.0, _toks(5000, 10), _toks(5100, 30))


def build_requests() -> list[Request]:
    """All requests in service (arrival) order, with request ids assigned.

    Returns:
        Eight Requests; turn k+1's prompt is turn k's x || y plus new tokens.
    """
    unordered: list[tuple[float, str, int, tuple[int, ...], tuple[int, ...]]] = []
    for conv, turns in _TURNS.items():
        history = SYS
        for k, (arrival, new, y) in enumerate(turns):
            x = history + new
            unordered.append((arrival, conv, k, x, y))
            history = x + y  # the next turn extends prompt AND output
    conv, arrival, x, y = _SHORT
    unordered.append((arrival, conv, 0, x, y))
    unordered.sort(key=lambda r: r[0])
    return [
        Request(request_id=i, conv_id=conv, turn=k, domain="global", x=x, y=y,
                arrival_t=arrival)
        for i, (arrival, conv, k, x, y) in enumerate(unordered)
    ]


def _check_design(truths: list[TruthRecord]) -> None:
    """Fail loudly if the generated run lost a property the table promises."""
    by = {(t.conv_id, t.turn): t for t in truths}
    problems = []
    if by[("A", 0)].hits != 0:
        problems.append("A0 must start on an empty cache")
    for conv in ("B", "C"):
        if by[(conv, 0)].hits < 1:
            problems.append(f"{conv}0 must hit the shared SYS block")
    c0 = by[("C", 0)]
    if c0.hits != c0.prompt_blocks:
        problems.append("C0 must hit every prompt block")
    for key in (("B", 1), ("A", 2)):
        t = by[key]
        if t.hits != t.prompt_blocks:
            problems.append(f"{key} (new content < B) must hit every prompt block")
    if by[("A", 2)].decode_blocks != 0:
        problems.append("A2 must complete no decode block")
    d = by[("D", 0)]
    if not (d.prompt_tokens < B and d.decode_blocks > 0 and d.request_id ==
            by[("A", 2)].request_id + 1):
        problems.append("D must have |x| < B, decode blocks, and follow A2")
    if problems:
        raise RuntimeError("fixture design violated: " + "; ".join(problems))


def generate(out_dir: Path) -> list[TruthRecord]:
    """Serve every request serially and write view.jsonl and truth.jsonl.

    Args:
        out_dir: directory for the two files (created if missing).

    Returns:
        The truth records, in service order.

    Raises:
        RuntimeError: if a turn would arrive before its previous turn ended,
            or the result violates the design table.
    """
    rng = random.Random(SEED)
    busy_until = 0.0
    ended: dict[str, float] = {}
    truths = []
    with ViewLogWriter(out_dir / "view.jsonl") as view, \
            TruthLogWriter(out_dir / "truth.jsonl") as truth_log:
        client = Client.create(CFG.label_scheme, Server(view), k1=K1, k2=K2)
        for req in build_requests():
            # a user can only send turn k+1 after reading turn k's reply
            if req.arrival_t < ended.get(req.conv_id, 0.0):
                raise RuntimeError(f"{req.conv_id} turn {req.turn} arrives before "
                                   f"its previous turn ended")
            # D8: serial service, start when the server is free
            start = max(req.arrival_t, busy_until)
            truth, busy_until = serve_request(client, req, CFG, start, rng)
            ended[req.conv_id] = busy_until
            truth_log.write(truth)
            truths.append(truth)
    _check_design(truths)
    return truths


def main(argv: list[str] | None = None) -> int:
    """CLI: regenerate the fixture, or with --check verify it is up to date."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="regenerate into a temp dir and compare with the committed files")
    args = ap.parse_args(argv)
    if not args.check:
        truths = generate(OUT_DIR)
        n_events = sum(t.n_events for t in truths)
        print(f"wrote {len(truths)} requests, {n_events} events to {OUT_DIR}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        generate(Path(tmp))
        stale = [n for n in ("view.jsonl", "truth.jsonl")
                 if not filecmp.cmp(Path(tmp) / n, OUT_DIR / n, shallow=False)]
    if stale:
        print(f"fixture out of date: {stale}; rerun without --check", file=sys.stderr)
        return 1
    print("fixture up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
