"""Tests for evaluation.eval_a1 and plot_a1 (Phase T13).

The fixture values below are computed by hand from the T8 design table
(tests/fixtures/make_a1_toy.py): 8 true requests, A1 recovers 6 exactly and
merges A2 with the short request D.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import pytest

from attacks.a1.a1_structure import run as run_a1
from evaluation.eval_a1 import align, evaluate, main
from securekv.truthlog import TruthRecord

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "a1_toy"


@pytest.fixture
def results(tmp_path):
    out = tmp_path / "results" / "a1_toy"
    run_a1(FIXTURE / "view.jsonl", out, 16)
    return out


@pytest.fixture
def metrics(results):
    return evaluate(results, FIXTURE)


# --- hand-computed values on the fixture ---


def test_segmentation_on_the_fixture(metrics):
    seg = metrics["segmentation"]
    assert (seg["n_exact"], seg["n_visible"], seg["exact"]) == (6, 8, 0.75)
    assert (seg["n_merged"], seg["n_split"]) == (1, 0)  # A2 + D merged
    assert metrics["invisible_rate"] == 0.0
    assert (metrics["n_true_requests"], metrics["n_inferred_requests"]) == (8, 7)


def test_block_counts_and_coverage_on_the_fixture(metrics):
    assert metrics["block_counts"] == {"p_acc": 1.0, "o_acc": 1.0, "both_acc": 1.0}
    # Proposition 1 item 1: must be 100%
    assert metrics["coverage"] == 1.0


def test_length_errors_on_the_fixture(metrics):
    le = metrics["length_error"]
    # |x| midpoints vs truth: 3.5 + .5 + .5 + 3.5 + 1.5 + .5 = 10 over 6 requests
    assert le["mae_x"] == pytest.approx(10 / 6)
    # |y| midpoints 32,32,48,48,32,16 vs 30,25,50,40,30,20: 2+7+2+8+2+4 = 25
    assert le["mae_y"] == pytest.approx(25 / 6)
    assert (le["n_x_T"], le["n_y_T"]) == (4, 6)
    assert le["mae_x_T"] < le["mae_x"]


def test_links_and_conversations_on_the_fixture(metrics):
    links = metrics["links"]
    # true pairs (A0,A1), (A1,A2), (B0,B1), (C0,C1): all four found, none extra
    assert (links["tp"], links["n_pred"], links["n_true"]) == (4, 4, 4)
    assert links["precision"] == links["recall"] == links["f1"] == 1.0
    conv = metrics["conversations"]
    # A, B, C rebuilt; D (one turn) was absorbed into A2, so it is lost
    assert (conv["reconstructed"], conv["turn_count_acc"]) == (0.75, 0.75)
    assert (conv["n_true"], conv["n_inferred"]) == (4, 3)


def test_baselines_on_the_fixture(metrics):
    base = metrics["baselines"]
    # medians of |x| = 10,24,36,56,86,91,104,141 and |y| = 2,20,25,30,30,30,40,50
    assert (base["median_x"], base["median_y"]) == (71.0, 30.0)
    assert base["mae_x"] == pytest.approx(165 / 6)
    assert base["mae_y"] == pytest.approx(45 / 6)
    # interleaved arrivals: no consecutive-in-time pair is a true turn pair
    assert base["prev_request_links"]["f1"] == 0.0
    assert base["prev_request_links"]["n_pred"] == 7
    # A1 beats both baselines
    assert metrics["length_error"]["mae_x"] < base["mae_x"]
    assert metrics["links"]["f1"] > base["prev_request_links"]["f1"]


def test_hit_rate_falls_back_to_truth_without_summary(metrics):
    # hits 0+1+1+4+5+4+8+0 = 23 over prompt blocks 2+3+1+5+5+6+8+0 = 30
    assert metrics["hit_rate"] == pytest.approx(23 / 30)
    assert metrics["summary"] is None
    assert (metrics["run"], metrics["block_size"]) == ("a1_toy", 16)


# --- a deliberately corrupted A1 output ---


def test_corrupted_length_drops_coverage_below_100(results, capsys):
    path = results / "a1_requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    # claim one block too many for A0's prompt
    rows[0].update(p=rows[0]["p"] + 1, x_lo=rows[0]["x_lo"] + 16, x_hi=rows[0]["x_hi"] + 16)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = evaluate(results, FIXTURE)
    assert m["coverage"] == pytest.approx(5 / 6)
    assert m["block_counts"]["p_acc"] == pytest.approx(5 / 6)
    assert main([str(results), str(FIXTURE)]) == 0
    assert "coverage" in capsys.readouterr().err


# --- alignment ---


def _truth(rid, s, e, conv="c", turn=0):
    return TruthRecord(request_id=rid, conv_id=conv, turn=turn, domain="d", arrival_t=0.0,
                       prompt_tokens=20, output_tokens=0, prompt_blocks=1, decode_blocks=0,
                       hits=0, seq_start=s, seq_end=e)


def test_align_counts_splits_and_merges_and_skips_invisible():
    truths = [_truth(0, 0, 3), _truth(1, None, None), _truth(2, 4, 5)]
    inferred = [{"idx": 0, "seq_start": 0, "seq_end": 1},
                {"idx": 1, "seq_start": 2, "seq_end": 4},
                {"idx": 2, "seq_start": 5, "seq_end": 5}]
    inf2true, true2inf, merged, split = align(inferred, truths)
    assert inf2true == {0: 0, 1: 0, 2: 2}
    # true 0 overlaps inferred 0 (2 seqs) and 1 (2 seqs): tie -> earlier
    assert true2inf == {0: 0, 1: None, 2: 1}
    assert (merged, split) == (1, 2)


# --- CLI and table ---


def test_cli_writes_metrics_and_upserts_one_table_row(results):
    assert main([str(results), str(FIXTURE)]) == 0
    assert main([str(results), str(FIXTURE)]) == 0  # rerun replaces, not duplicates
    m = json.loads((results / "a1_metrics.json").read_text())
    assert m["coverage"] == 1.0
    with (results.parent / "a1_table.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["run"] == "a1_toy"
    assert float(rows[0]["segmentation_exact"]) == 0.75


def test_cli_usage_error():
    assert main(["only-one-arg"]) == 2


# --- the figure ---


def test_plot_writes_a_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from evaluation.eval_a1 import TABLE_COLUMNS
    from evaluation.plot_a1 import plot

    table = tmp_path / "a1_table.csv"
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        for b in (16, 256):
            for g in ("global", "org", "user"):
                w.writerow({c: "" for c in TABLE_COLUMNS} | {
                    "run": f"a1_b{b}_{g}", "block_size": b, "granularity": g,
                    "mae_x": b / 4, "mae_y": b / 3, "link_f1": 0.9, "hit_rate": 0.8,
                    "base_mae_x": 300, "base_mae_y": 120, "base_link_f1": 0.05})
    for suffix in (".png", ".pdf"):
        out = plot(table, tmp_path / f"fig{suffix}")
        assert out.exists() and out.stat().st_size > 1000


def test_plot_rejects_an_empty_table(tmp_path):
    pytest.importorskip("matplotlib")
    from evaluation.plot_a1 import plot

    table = tmp_path / "a1_table.csv"
    table.write_text("run,block_size\n")
    with pytest.raises(ValueError, match="no rows"):
        plot(table, tmp_path / "x.png")


def test_only_plot_a1_imports_matplotlib():
    # CLAUDE.md §2: matplotlib only in evaluation/plot_a1.py
    offenders = []
    for path in REPO.glob("**/*.py"):
        if ".venv" in path.parts or path.name == "plot_a1.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(n.split(".")[0] == "matplotlib" for n in names):
                offenders.append(str(path.relative_to(REPO)))
    assert offenders == []
