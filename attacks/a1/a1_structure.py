"""Attack A1 CLI: structure recovery from a server view (Phase T12).

Implements: Proposal §8.2 A1 end to end: segment the view into requests,
count blocks and bound lengths (Proposition 1 item 1), link turns into
conversations (item 2), using order and timing (item 3).
Role: python -m attacks.a1.a1_structure <view.jsonl> <out_dir> --block-size B
writes, for evaluation/eval_a1 (T13):
  a1_requests.jsonl       one line per inferred request
  a1_conversations.jsonl  one line per inferred conversation
  a1_meta.json            B, decode mode, counts, fitted timing rates
B is public (engine configuration); nothing but the view is read.
Public API: run, main.
Decisions applied: D5, D15.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from attacks.a1.count import block_lengths, fit_timing, timing_estimates
from attacks.a1.link import build_conversations, find_parents
from attacks.a1.segment import segment
from securekv.viewlog import read_view


def run(view_path: str | Path, out_dir: str | Path, B: int,
        decode_store: str = "end") -> dict[str, Any]:
    """Run A1 on one view file and write its outputs.

    Args:
        view_path: the server's view (view.jsonl).
        out_dir: output directory (created if missing).
        B: block size.
        decode_store: how the engine stores decode blocks ("end" by default).

    Returns:
        The meta dict written to a1_meta.json.
    """
    events = list(read_view(view_path))
    # Step 1: requests (Proposition 1 item 3: order and timing)
    reqs = segment(events, decode_store)
    # Step 2: lengths (item 1); A1-T only where t_decode is the end of generation
    lengths = [block_lengths(r, B) for r in reqs]
    fit = fit_timing(reqs, lengths, B) if decode_store == "end" else None
    # Step 3: turns and conversations (item 2)
    parents = find_parents(reqs)
    convs, turn, conv_of = build_conversations(parents)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "a1_requests.jsonl").open("w", encoding="utf-8") as f:
        for r, n, parent in zip(reqs, lengths, parents):
            x_t, y_t = timing_estimates(r, n, fit, B) if fit else (None, None)
            f.write(json.dumps({
                "idx": r.idx, "seq_start": r.seq_start, "seq_end": r.seq_end,
                "t_get": r.t_get, "t_prefill": r.t_prefill, "t_decode": r.t_decode,
                "n_gets": len(r.gets), "h": n.h, "p": n.p, "o": n.o,
                "x_lo": n.x_lo, "x_hi": n.x_hi, "y_lo": n.y_lo, "y_hi": n.y_hi,
                "x_mid": n.x_mid, "y_mid": n.y_mid,
                "x_tok_T": x_t, "y_tok_T": y_t,  # A1-T (timing), reported separately
                "parent": parent, "conv": conv_of[r.idx], "turn": turn[r.idx],
            }) + "\n")
    with (out / "a1_conversations.jsonl").open("w", encoding="utf-8") as f:
        for c in convs:
            po = [(lengths[i].p, lengths[i].o) for i in c.requests]
            # blocks of new user content in turn k+1: its prompt minus what
            # turn k's prompt and output already covered
            new_blocks = [po[k + 1][0] - (po[k][0] + po[k][1]) for k in range(len(po) - 1)]
            f.write(json.dumps({
                "conv": c.conv, "n_turns": len(c.requests), "requests": c.requests,
                "turns": po, "new_user_blocks": new_blocks, "branching": c.branching,
            }) + "\n")
    meta = {
        "block_size": B, "decode_store": decode_store, "n_events": len(events),
        "n_requests": len(reqs), "n_conversations": len(convs),
        "n_links": sum(p is not None for p in parents),
        "timing_fit": None if fit is None else {
            "prefill_s_per_token": fit.prefill_s_per_token,
            "decode_s_per_token": fit.decode_s_per_token,
            "n_prefill": fit.n_prefill, "n_decode": fit.n_decode,
        },
    }
    (out / "a1_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; prints the meta summary."""
    ap = argparse.ArgumentParser(description="Attack A1: structure recovery from a view")
    ap.add_argument("view", help="the server's view.jsonl")
    ap.add_argument("out_dir", help="directory for a1_*.jsonl outputs")
    ap.add_argument("--block-size", type=int, required=True, help="B (engine configuration)")
    ap.add_argument("--decode-store", choices=("end", "incremental"), default="end")
    args = ap.parse_args(argv)
    meta = run(args.view, args.out_dir, args.block_size, args.decode_store)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
