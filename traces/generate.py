"""Trace generator: replay a conversation dataset through SecureKV (Phase T11).

Implements: the trace generator of Proposal §10 item 2. It replays a dataset
through the access protocol (§4.2) with configurable B and domain granularity
(§8.3) and logs the server's view (§6.1). Values are dummy bytes (D6).
Role: CLI entry point for experiment runs,
    python -m traces.generate --config configs/<run>.yaml [--out logs/]
writing logs/<name>/{view.jsonl, truth.jsonl, summary.json, config.json}.
Attacks read view.jsonl; only evaluation reads truth.jsonl (D15).
Public API: load_config, generate, summarize, main.
Decisions applied: D5, D6, D7, D8, D9, D15, D18.
"""

from __future__ import annotations

import argparse
import heapq
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from securekv.client import Client
from securekv.params import RunConfig, kv_block_bytes
from securekv.protocol import Request, serve_request
from securekv.store import Server
from securekv.truthlog import TruthLogWriter, TruthRecord
from securekv.viewlog import ViewLogWriter
from traces.clock import conversation_starts, think_time
from traces.domains import assign_users_and_orgs, domain_for
from traces.tokenization import TokenizerLike, Turn, load_tokenizer, render_turns
from traces.workloads.multiturn import load_conversations

ARCH_KEYS = ("num_layers", "num_kv_heads", "head_dim", "dtype_bytes")


# --- configuration ---


def load_config(path: str | Path) -> RunConfig:
    """Parse a run YAML; keys map 1:1 onto RunConfig (unknown keys are errors).

    Raises:
        ValueError: if the file is not a mapping or has unknown/invalid keys.
    """
    import yaml  # traces extra; imported here so the rest runs without it

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    return RunConfig.from_dict(data)


def _git_commit() -> str | None:
    """HEAD of the repository this file lives in, or None outside git."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


# --- the run ---


@dataclass(frozen=True)
class _Conv:
    """A conversation ready to serve: its domain and per-turn tokens."""

    conv_id: str
    domain: str
    turns: list[Turn]


def _prepare(cfg: RunConfig, tok: TokenizerLike) -> tuple[list[_Conv], list[float]]:
    """Step 1: load, assign tenants, tokenise; and draw Poisson start times.

    Each random choice has its own stream derived from cfg.seed, so e.g. the
    B=16 and B=256 runs of one seed get identical samples, orgs and starts.
    """
    convs = load_conversations(cfg.dataset, cfg.n_conversations, cfg.seed)
    convs = assign_users_and_orgs(convs, cfg.n_orgs, random.Random(f"{cfg.seed}/orgs"))
    prepared = [_Conv(c.conv_id, domain_for(c, cfg.granularity), render_turns(c.messages, tok))
                for c in convs]
    starts = conversation_starts(len(prepared), cfg.timing.conv_arrival_rate,
                                 random.Random(f"{cfg.seed}/starts"))
    return prepared, starts


def generate(
    cfg: RunConfig,
    out_root: str | Path = "logs",
    *,
    tokenizer: TokenizerLike | None = None,
    arch: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run one experiment and write its four output files.

    Args:
        cfg: the run configuration; output goes to out_root/cfg.name/.
        out_root: parent directory of run outputs.
        tokenizer: tokenizer to use; default load_tokenizer(cfg.tokenizer_name).
        arch: optional model architecture (ARCH_KEYS) for the real |v| (D6).

    Returns:
        The summary dict also written to summary.json.
    """
    out = Path(out_root) / cfg.name
    tok = tokenizer if tokenizer is not None else load_tokenizer(cfg.tokenizer_name)
    convs, starts = _prepare(cfg, tok)
    think_rng = random.Random(f"{cfg.seed}/think")
    jitter_rng = random.Random(f"{cfg.seed}/jitter")

    truths: list[TruthRecord] = []
    with ViewLogWriter(out / "view.jsonl") as view, \
            TruthLogWriter(out / "truth.jsonl") as truth_log:
        # Step 2: fresh random keys; the view does not depend on them (Theorem 3)
        client = Client.create(cfg.label_scheme, Server(view))
        # Step 3: event-driven serial scheduler (D8). Turn k+1 arrives a think
        # time after turn k ENDS, so arrivals are generated as service proceeds.
        # Heap entries (arrival_t, conv index, turn): the index breaks ties
        # deterministically.
        heap = [(starts[i], i, 0) for i in range(len(convs))]
        heapq.heapify(heap)
        busy_until = 0.0
        while heap:
            arrival, i, k = heapq.heappop(heap)
            conv = convs[i]
            turn = conv.turns[k]
            req = Request(request_id=len(truths), conv_id=conv.conv_id, turn=k,
                          domain=conv.domain, x=turn.x, y=turn.y, arrival_t=arrival,
                          prefix_ok=turn.prefix_ok)
            start = max(arrival, busy_until)
            truth, busy_until = serve_request(client, req, cfg, start, jitter_rng)
            # Step 4: ground truth, kept apart from the view (D15)
            truth_log.write(truth)
            truths.append(truth)
            if k + 1 < len(conv.turns):
                heapq.heappush(heap, (busy_until + think_time(cfg.timing, think_rng), i, k + 1))
        n_events = view.next_seq

    # Steps 5-6: summary and config
    summary = summarize(truths, n_conversations=len(convs), n_events=n_events)
    summary["simulated_value_bytes"] = cfg.value_size
    if arch is not None:
        summary["real_value_bytes"] = kv_block_bytes(block_size=cfg.block_size, **arch)
    _write_json(out / "summary.json", summary)
    _write_json(out / "config.json", {"run": cfg.to_dict(), "arch": arch,
                                      "git_commit": _git_commit()})
    return summary


def summarize(truths: list[TruthRecord], *, n_conversations: int, n_events: int
              ) -> dict[str, Any]:
    """Run-level statistics from the truth records (written to summary.json).

    hit_rate = sum(hits) / sum(prompt_blocks) is the cache-efficiency side of
    the leakage-vs-efficiency study (Proposal §8.3); invisible_rate is the
    fraction of requests that produced no view events at all.
    """
    n = len(truths)
    prompt_blocks = sum(t.prompt_blocks for t in truths)

    def frac(count: int, total: int) -> float:
        return count / total if total else 0.0

    return {
        "n_conversations": n_conversations,
        "n_requests": n,
        "n_events": n_events,
        "hit_rate": frac(sum(t.hits for t in truths), prompt_blocks),
        "prefix_fail_rate": frac(sum(not t.prefix_ok for t in truths), n),
        "invisible_rate": frac(sum(t.n_events == 0 for t in truths), n),
        "mean_prompt_blocks": frac(prompt_blocks, n),
        "mean_decode_blocks": frac(sum(t.decode_blocks for t in truths), n),
    }


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --- CLI ---


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m traces.generate --config <yaml> [--out logs/] [arch flags]."""
    ap = argparse.ArgumentParser(description="Replay a dataset through SecureKV")
    ap.add_argument("--config", required=True, help="run YAML (keys of RunConfig)")
    ap.add_argument("--out", default="logs", help="parent directory for run outputs")
    arch_group = ap.add_argument_group(
        "architecture (optional, all four or none): reports the real |v| (D6)")
    for key in ARCH_KEYS:
        arch_group.add_argument(f"--{key.replace('_', '-')}", type=int, dest=key)
    args = ap.parse_args(argv)
    given = {k: getattr(args, k) for k in ARCH_KEYS if getattr(args, k) is not None}
    if given and len(given) != len(ARCH_KEYS):
        ap.error(f"give all of --num-layers --num-kv-heads --head-dim --dtype-bytes or none "
                 f"(got {sorted(given)})")
    cfg = load_config(args.config)
    summary = generate(cfg, args.out, arch=given or None)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
