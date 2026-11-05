"""Convert ShareGPT-style dumps to the normalised conversation JSONL (Phase T10).

Implements: data preparation for the A1 workload (Proposal §8.4).
Role: run once per dataset,
    python -m traces.workloads.convert_sharegpt <in.json|in.jsonl> <out.jsonl>
and point RunConfig.dataset at the output. Only maps formats; the shape
filters (alternation, final reply, turn bounds) are applied by
multiturn.load_conversations so they stay in one place.
Public API: convert_record, convert, main.
Decisions applied: none.

Input: a JSON array, or JSONL, of
    {"id": ..., "conversations": [{"from": "human"|"gpt"|"system", "value": ...}]}
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# ShareGPT speaker names -> chat roles; a conversation with any other speaker
# (e.g. "bing", "tool") is dropped rather than guessed at
ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "chatgpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def convert_record(rec: Any) -> list[dict[str, str]] | None:
    """Messages of one ShareGPT record, or None if it can't be mapped.

    Args:
        rec: {"conversations": [{"from": ..., "value": ...}, ...], ...}.

    Returns:
        [{"role": ..., "content": ...}, ...], or None for a record without a
        conversation list, with an unknown speaker, or with non-str text.
    """
    if not isinstance(rec, dict) or not isinstance(rec.get("conversations"), list):
        return None
    messages = []
    for turn in rec["conversations"]:
        if not isinstance(turn, dict):
            return None
        role = ROLE_MAP.get(turn.get("from"))
        value = turn.get("value")
        if role is None or not isinstance(value, str):
            return None
        messages.append({"role": role, "content": value})
    return messages


def _records(path: Path) -> Iterator[Any]:
    """Yield records from a JSON array or a JSONL file."""
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        yield from json.loads(text)
        return
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not JSON") from e


def convert(src: str | Path, dst: str | Path) -> tuple[int, int]:
    """Convert a ShareGPT file to normalised JSONL.

    conv_id is the record's "id" (or its index if absent); a repeated id gets
    "#<index>" appended so ids stay unique, as load_conversations requires.

    Args:
        src: input JSON array or JSONL.
        dst: output JSONL (overwritten).

    Returns:
        (written, dropped) record counts.
    """
    written = dropped = 0
    seen: set[str] = set()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as out:
        for i, rec in enumerate(_records(Path(src))):
            messages = convert_record(rec)
            if messages is None:
                dropped += 1
                continue
            conv_id = str(rec.get("id", i))
            if conv_id in seen:
                conv_id = f"{conv_id}#{i}"
            seen.add(conv_id)
            out.write(json.dumps({"conv_id": conv_id, "messages": messages},
                                 ensure_ascii=False) + "\n")
            written += 1
    return written, dropped


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; prints the counts."""
    ap = argparse.ArgumentParser(description="ShareGPT -> normalised conversation JSONL")
    ap.add_argument("src", help="ShareGPT JSON array or JSONL")
    ap.add_argument("dst", help="output JSONL")
    args = ap.parse_args(argv)
    written, dropped = convert(args.src, args.dst)
    print(f"wrote {written} conversations to {args.dst}; dropped {dropped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
