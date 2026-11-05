"""Score attack A1 against ground truth, with baselines (Phase T13).

Implements: the A1 metrics of decisions D16 (ours; the proposal gives none
for A1, §8.2 only says A1 "quantifies how precisely it is revealed"):
segmentation, invisible rate, block-count accuracy, interval coverage, length
error (block midpoints and A1-T timing), link precision/recall/F1 and
conversation reconstruction; plus two no-leakage baselines (dataset-median
lengths; link each request to the one before it in time).
Role: python -m evaluation.eval_a1 results/<run>/ logs/<run>/ reads
a1_requests.jsonl (attack output) and truth.jsonl (+ summary.json, config.json
if present), writes results/<run>/a1_metrics.json and upserts the run's row in
results/a1_table.csv (the parent directory of results/<run>/).
Public API: align, evaluate, table_row, main.
Decisions applied: D15, D16, D18.

Interpreting coverage: if A1 segments a request correctly, Proposition 1
item 1 guarantees the true |x| and |y| lie in its intervals, so coverage on
exactly segmented requests must be 100%; anything less is a bug.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from securekv.truthlog import TruthRecord, read_truth

TABLE_COLUMNS = [
    "run", "block_size", "granularity", "n_requests", "invisible_rate", "segmentation_exact",
    "n_merged", "n_split", "p_acc", "o_acc", "coverage", "mae_x", "mae_y", "mae_x_T",
    "mae_y_T", "link_p", "link_r", "link_f1", "conv_recon", "turn_count_acc",
    "base_mae_x", "base_mae_y", "base_link_f1", "hit_rate",
]


# --- inputs ---


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


# --- alignment: maximum overlap of seq ranges (plan T13) ---


def align(inferred: list[dict[str, Any]], truths: list[TruthRecord]
          ) -> tuple[dict[int, int | None], dict[int, int | None], int, int]:
    """Match inferred and true requests by maximum overlap of [seq_start, seq_end].

    Both sides partition the same view, so each seq belongs to exactly one
    true request (or none) and one inferred request.

    Returns:
        (inf2true, true2inf, n_merged, n_split): idx -> request_id and back
        (None if no overlap; ties go to the earlier one), the number of
        inferred requests spanning several true ones, and the number of true
        requests spanning several inferred ones.
    """
    seq_true: dict[int, int] = {}
    for t in truths:
        if t.seq_start is not None:
            for s in range(t.seq_start, t.seq_end + 1):
                seq_true[s] = t.request_id
    overlap: dict[tuple[int, int], int] = Counter()
    for r in inferred:
        for s in range(r["seq_start"], r["seq_end"] + 1):
            if s in seq_true:
                overlap[(r["idx"], seq_true[s])] += 1
    by_inf: dict[int, list[tuple[int, int]]] = defaultdict(list)
    by_true: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (i, t), n in overlap.items():
        by_inf[i].append((n, t))
        by_true[t].append((n, i))

    def best(cands: list[tuple[int, int]]) -> int:
        # largest overlap, then the earlier request
        return max(cands, key=lambda c: (c[0], -c[1]))[1]

    inf2true = {r["idx"]: (best(by_inf[r["idx"]]) if by_inf[r["idx"]] else None)
                for r in inferred}
    true2inf = {t.request_id: (best(by_true[t.request_id]) if by_true[t.request_id] else None)
                for t in truths}
    n_merged = sum(len(v) > 1 for v in by_inf.values())
    n_split = sum(len(v) > 1 for v in by_true.values())
    return inf2true, true2inf, n_merged, n_split


# --- metrics ---


def _prf(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> dict[str, Any]:
    tp = len(pred & true)
    p, r = _ratio(tp, len(pred)), _ratio(tp, len(true))
    f1 = 2 * p * r / (p + r) if p and r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp,
            "n_pred": len(pred), "n_true": len(true)}


def _true_pairs(truths: list[TruthRecord]) -> set[tuple[int, int]]:
    """(turn k, turn k+1) request-id pairs of every true conversation."""
    convs: dict[str, list[TruthRecord]] = defaultdict(list)
    for t in truths:
        convs[t.conv_id].append(t)
    pairs = set()
    for ts in convs.values():
        ts.sort(key=lambda t: t.turn)
        pairs |= {(a.request_id, b.request_id) for a, b in zip(ts, ts[1:])}
    return pairs


def evaluate(results_dir: str | Path, logs_dir: str | Path) -> dict[str, Any]:
    """Compute every A1 metric and baseline for one run.

    Args:
        results_dir: holds a1_requests.jsonl (and a1_meta.json).
        logs_dir: holds truth.jsonl (and summary.json, config.json if present).

    Returns:
        The metrics dict (also the content of a1_metrics.json).
    """
    results_dir, logs_dir = Path(results_dir), Path(logs_dir)
    inferred = _read_jsonl(results_dir / "a1_requests.jsonl")
    truths = list(read_truth(logs_dir / "truth.jsonl"))
    by_id = {t.request_id: t for t in truths}
    inf_by_idx = {r["idx"]: r for r in inferred}
    inf2true, true2inf, n_merged, n_split = align(inferred, truths)

    # Segmentation: an inferred request with exactly a true request's seq range
    visible = [t for t in truths if t.seq_start is not None]
    true_range = {(t.seq_start, t.seq_end): t for t in visible}
    exact = [(r, true_range[(r["seq_start"], r["seq_end"])]) for r in inferred
             if (r["seq_start"], r["seq_end"]) in true_range]

    # Block counts, coverage and length error on exactly segmented requests
    def covered(r: dict[str, Any], t: TruthRecord) -> bool:
        return (r["x_lo"] <= t.prompt_tokens <= r["x_hi"]
                and r["y_lo"] <= t.output_tokens <= r["y_hi"])

    def mae(pairs: list[tuple[float, int]]) -> float | None:
        return statistics.fmean(abs(a - b) for a, b in pairs) if pairs else None

    x_T = [(r["x_tok_T"], t.prompt_tokens) for r, t in exact if r.get("x_tok_T") is not None]
    y_T = [(r["y_tok_T"], t.output_tokens) for r, t in exact if r.get("y_tok_T") is not None]

    # Baseline 1 (no leakage): every request gets the dataset median length
    med_x = statistics.median(t.prompt_tokens for t in truths) if truths else 0
    med_y = statistics.median(t.output_tokens for t in truths) if truths else 0

    # Links: map each inferred parent -> child onto true request ids
    pred_pairs = set()
    for r in inferred:
        if r["parent"] is not None:
            a, b = inf2true.get(r["parent"]), inf2true.get(r["idx"])
            if a is not None and b is not None:
                pred_pairs.add((a, b))
    true_pairs = _true_pairs(truths)
    # Baseline 2 (order only): link each request to the one before it in time
    order = sorted(truths, key=lambda t: t.request_id)
    base_pairs = {(a.request_id, b.request_id) for a, b in zip(order, order[1:])}

    # Conversations: reconstructed iff some inferred conversation maps exactly
    # onto the true one, turn by turn
    inf_convs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in inferred:
        inf_convs[r["conv"]].append(r)
    inf_conv_seqs = {conv: tuple(inf2true[r["idx"]] for r in
                                 sorted(rs, key=lambda r: (r["turn"], r["idx"])))
                     for conv, rs in inf_convs.items()}
    true_convs: dict[str, list[TruthRecord]] = defaultdict(list)
    for t in truths:
        true_convs[t.conv_id].append(t)
    recon = turn_ok = 0
    mapped = set(inf_conv_seqs.values())
    for ts in true_convs.values():
        ts.sort(key=lambda t: t.turn)
        recon += tuple(t.request_id for t in ts) in mapped
        first = true2inf.get(ts[0].request_id)
        if first is not None:
            turn_ok += len(inf_conv_seqs[inf_by_idx[first]["conv"]]) == len(ts)

    summary = _read_json(logs_dir / "summary.json")
    config = _read_json(logs_dir / "config.json")
    meta = _read_json(results_dir / "a1_meta.json") or {}
    run_cfg = (config or {}).get("run", {})
    hit_rate = (summary or {}).get("hit_rate", _ratio(sum(t.hits for t in truths),
                                                      sum(t.prompt_blocks for t in truths)))
    return {
        "run": run_cfg.get("name", logs_dir.name),
        "block_size": run_cfg.get("block_size", meta.get("block_size")),
        "granularity": run_cfg.get("granularity"),
        "n_true_requests": len(truths),
        "n_inferred_requests": len(inferred),
        "invisible_rate": _ratio(len(truths) - len(visible), len(truths)),
        "segmentation": {
            "exact": _ratio(len(exact), len(visible)), "n_exact": len(exact),
            "n_visible": len(visible), "n_merged": n_merged, "n_split": n_split,
        },
        "block_counts": {
            "p_acc": _ratio(sum(r["p"] == t.prompt_blocks for r, t in exact), len(exact)),
            "o_acc": _ratio(sum(r["o"] == t.decode_blocks for r, t in exact), len(exact)),
            "both_acc": _ratio(sum(r["p"] == t.prompt_blocks and r["o"] == t.decode_blocks
                                   for r, t in exact), len(exact)),
        },
        "coverage": _ratio(sum(covered(r, t) for r, t in exact), len(exact)),
        "length_error": {
            "mae_x": mae([(r["x_mid"], t.prompt_tokens) for r, t in exact]),
            "mae_y": mae([(r["y_mid"], t.output_tokens) for r, t in exact]),
            "mae_x_T": mae(x_T), "n_x_T": len(x_T),
            "mae_y_T": mae(y_T), "n_y_T": len(y_T),
        },
        "links": _prf(pred_pairs, true_pairs),
        "conversations": {
            "reconstructed": _ratio(recon, len(true_convs)),
            "turn_count_acc": _ratio(turn_ok, len(true_convs)),
            "n_true": len(true_convs), "n_inferred": len(inf_conv_seqs),
        },
        "baselines": {
            "median_x": med_x, "median_y": med_y,
            "mae_x": mae([(med_x, t.prompt_tokens) for _, t in exact]),
            "mae_y": mae([(med_y, t.output_tokens) for _, t in exact]),
            "prev_request_links": _prf(base_pairs, true_pairs),
        },
        "hit_rate": hit_rate,
        "summary": summary,
    }


# --- outputs ---


def table_row(m: dict[str, Any]) -> dict[str, Any]:
    """Flatten a metrics dict into one a1_table.csv row."""
    return {
        "run": m["run"], "block_size": m["block_size"], "granularity": m["granularity"],
        "n_requests": m["n_true_requests"], "invisible_rate": m["invisible_rate"],
        "segmentation_exact": m["segmentation"]["exact"],
        "n_merged": m["segmentation"]["n_merged"], "n_split": m["segmentation"]["n_split"],
        "p_acc": m["block_counts"]["p_acc"], "o_acc": m["block_counts"]["o_acc"],
        "coverage": m["coverage"],
        "mae_x": m["length_error"]["mae_x"], "mae_y": m["length_error"]["mae_y"],
        "mae_x_T": m["length_error"]["mae_x_T"], "mae_y_T": m["length_error"]["mae_y_T"],
        "link_p": m["links"]["precision"], "link_r": m["links"]["recall"],
        "link_f1": m["links"]["f1"],
        "conv_recon": m["conversations"]["reconstructed"],
        "turn_count_acc": m["conversations"]["turn_count_acc"],
        "base_mae_x": m["baselines"]["mae_x"], "base_mae_y": m["baselines"]["mae_y"],
        "base_link_f1": m["baselines"]["prev_request_links"]["f1"],
        "hit_rate": m["hit_rate"],
    }


def _upsert_row(table: Path, row: dict[str, Any]) -> None:
    """Write `row` into the CSV, replacing an earlier row of the same run."""
    rows = []
    if table.exists():
        with table.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run"] != str(row["run"])]
    rows.append(row)
    with table.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m evaluation.eval_a1 results/<run>/ logs/<run>/."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m evaluation.eval_a1 results/<run>/ logs/<run>/",
              file=sys.stderr)
        return 2
    results_dir, logs_dir = Path(args[0]), Path(args[1])
    m = evaluate(results_dir, logs_dir)
    (results_dir / "a1_metrics.json").write_text(json.dumps(m, indent=2) + "\n",
                                                 encoding="utf-8")
    _upsert_row(results_dir.resolve().parent / "a1_table.csv", table_row(m))
    print(json.dumps(table_row(m), indent=2))
    if m["coverage"] is not None and m["coverage"] < 1:
        print(f"WARNING: interval coverage {m['coverage']:.4f} < 1: protocol or A1 bug",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
