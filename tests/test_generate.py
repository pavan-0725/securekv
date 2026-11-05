"""Tests for traces.generate (Phase T11): an end-to-end run on an inline fixture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from securekv.params import RunConfig, kv_block_bytes
from securekv.truthlog import TruthRecord, read_truth
from securekv.viewlog import read_view
from traces import generate as gen

REPO = Path(__file__).resolve().parents[1]


class FakeTok:
    """Byte-level ChatML-like tokenizer: [1, role] + bytes + [2] per message."""

    ROLE = {"system": 3, "user": 4, "assistant": 5}

    def encode(self, text, add_special_tokens=False):
        return [b + 10 for b in text.encode()]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        out = []
        for m in messages:
            out += [1, self.ROLE[m["role"]]] + self.encode(m["content"]) + [2]
        return out + ([1, 5] if add_generation_prompt else [])


SYS = {"role": "system", "content": "You are a careful assistant for a CS 666 project."}


def _conv(i: int, turns: int) -> dict:
    msgs = [SYS]
    for k in range(turns):
        msgs += [{"role": "user", "content": f"conversation {i} question {k}: " + "x" * (7 * k)},
                 {"role": "assistant", "content": f"answer {k} to {i}, " + "y" * (11 * i)}]
    return {"conv_id": f"conv-{i}", "messages": msgs}


@pytest.fixture
def dataset(tmp_path):
    p = tmp_path / "convs.jsonl"
    p.write_text("".join(json.dumps(_conv(i, 2 + i % 2)) + "\n" for i in range(5)))
    return p


def _cfg(dataset, **kw) -> RunConfig:
    base = dict(name="toy", model_id="m", tokenizer_name="fake", block_size=16,
                granularity="global", dataset=str(dataset), n_conversations=5, n_orgs=2,
                seed=3)
    return RunConfig.from_dict(base | kw)


def _run(tmp_path, dataset, sub="logs", **kw):
    cfg = _cfg(dataset, **kw)
    summary = gen.generate(cfg, tmp_path / sub, tokenizer=FakeTok())
    return tmp_path / sub / cfg.name, summary


# --- the run completes and its files are consistent ---


def test_run_writes_all_four_files(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset)
    assert {p.name for p in out.iterdir()} == {"view.jsonl", "truth.jsonl", "summary.json",
                                              "config.json"}


def test_view_passes_read_view_and_truth_ranges_partition_it(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset)
    events = list(read_view(out / "view.jsonl"))
    truths = list(read_truth(out / "truth.jsonl"))
    covered = [s for t in truths if t.seq_start is not None
               for s in range(t.seq_start, t.seq_end + 1)]
    assert covered == [e.seq for e in events] == list(range(len(events)))


def test_summary_counts_equal_recomputed_counts(tmp_path, dataset):
    out, summary = _run(tmp_path, dataset)
    truths = list(read_truth(out / "truth.jsonl"))
    events = list(read_view(out / "view.jsonl"))
    assert json.loads((out / "summary.json").read_text()) == summary
    assert summary["n_conversations"] == 5
    assert summary["n_requests"] == len(truths) == 2 + 3 + 2 + 3 + 2
    assert summary["n_events"] == len(events)
    assert summary["hit_rate"] == pytest.approx(
        sum(t.hits for t in truths) / sum(t.prompt_blocks for t in truths))
    assert summary["invisible_rate"] == sum(t.n_events == 0 for t in truths) / len(truths)
    assert summary["prefix_fail_rate"] == 0.0
    assert summary["mean_decode_blocks"] == pytest.approx(
        sum(t.decode_blocks for t in truths) / len(truths))
    assert summary["simulated_value_bytes"] == 64
    assert "real_value_bytes" not in summary


def test_same_seed_gives_identical_outputs(tmp_path, dataset):
    a, _ = _run(tmp_path, dataset, sub="a")
    b, _ = _run(tmp_path, dataset, sub="b")
    # fresh random keys each run, yet the view is byte-identical (Theorem 3)
    for name in ("view.jsonl", "truth.jsonl", "summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    ca, cb = (json.loads((d / "config.json").read_text()) for d in (a, b))
    ca.pop("git_commit"), cb.pop("git_commit")
    assert ca == cb


def test_different_seed_changes_the_trace(tmp_path, dataset):
    a, _ = _run(tmp_path, dataset, sub="a", seed=1)
    b, _ = _run(tmp_path, dataset, sub="b", seed=2)
    assert (a / "view.jsonl").read_bytes() != (b / "view.jsonl").read_bytes()


# --- the scheduler (D8, D9) ---


def test_serial_scheduler_order_and_timing(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset)
    truths = list(read_truth(out / "truth.jsonl"))
    assert [t.request_id for t in truths] == list(range(len(truths)))
    prev_end = 0.0
    last_turn: dict[str, TruthRecord] = {}
    for t in truths:
        start, end = t.extra["start_t"], t.extra["end_t"]
        # serial service: start when the request arrived and the server is free
        assert start == max(t.arrival_t, prev_end)
        prev_end = end
        if t.conv_id in last_turn:
            before = last_turn[t.conv_id]
            # turn k+1 arrives only after turn k ended (plus think time)
            assert t.turn == before.turn + 1
            assert t.arrival_t >= before.extra["end_t"]
        else:
            assert t.turn == 0
        last_turn[t.conv_id] = t
    # conversations interleave: service order is not conversation order
    assert [t.conv_id for t in truths] != sorted(t.conv_id for t in truths)



def test_later_turns_reuse_earlier_blocks(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset)
    by_turn = {(t.conv_id, t.turn): t for t in read_truth(out / "truth.jsonl")}
    for (conv, k), t in by_turn.items():
        if k > 0:
            prev = by_turn[(conv, k - 1)]
            # turn k hits at least every block turn k-1 cached (Proposal §8.2)
            assert t.hits >= prev.prompt_blocks + prev.decode_blocks


@pytest.mark.parametrize("granularity,expected", [
    ("global", {"global"}),
    ("org", None),
    ("user", {f"user-{i}" for i in range(5)}),
])
def test_domains_follow_the_granularity(tmp_path, dataset, granularity, expected):
    out, _ = _run(tmp_path, dataset, granularity=granularity)
    truths = list(read_truth(out / "truth.jsonl"))
    domains = {t.domain for t in truths}
    if expected is None:
        assert domains <= {"org-0", "org-1"}
    else:
        assert domains == expected
    # a conversation never changes domain, so A1 linking is unaffected (plan §6)
    per_conv = {}
    for t in truths:
        assert per_conv.setdefault(t.conv_id, t.domain) == t.domain


def test_global_domain_shares_the_system_prompt_across_conversations(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset, granularity="global")
    first_turns = [t for t in read_truth(out / "truth.jsonl") if t.turn == 0]
    # the system prompt spans 3 full blocks; every conversation after the first hits them
    assert sorted(t.hits >= 3 for t in first_turns) == [False] + [True] * 4


# --- config.json and the real |v| ---


def test_config_json_records_the_run_and_commit(tmp_path, dataset):
    out, _ = _run(tmp_path, dataset)
    cfg = json.loads((out / "config.json").read_text())
    assert RunConfig.from_dict(cfg["run"]) == _cfg(dataset)
    assert cfg["arch"] is None
    assert cfg["git_commit"] is None or len(cfg["git_commit"]) == 40


def test_architecture_gives_the_real_value_size(tmp_path, dataset):
    arch = dict(num_layers=24, num_kv_heads=2, head_dim=64, dtype_bytes=2)
    summary = gen.generate(_cfg(dataset), tmp_path, tokenizer=FakeTok(), arch=arch)
    assert summary["real_value_bytes"] == kv_block_bytes(block_size=16, **arch) == 196_608


# --- YAML configs and the CLI (need the traces extra) ---


def test_the_six_a1_configs_parse_and_differ_only_in_b_and_granularity():
    pytest.importorskip("yaml")
    cfgs = {p.stem: gen.load_config(p) for p in sorted((REPO / "configs").glob("a1_*.yaml"))}
    assert set(cfgs) == {f"a1_b{b}_{g}" for b in (16, 256) for g in ("global", "org", "user")}
    for stem, c in cfgs.items():
        assert c.name == stem and stem == f"a1_b{c.block_size}_{c.granularity}"
    common = {(c.model_id, c.dataset, c.n_conversations, c.seed, c.label_scheme,
               c.decode_store) for c in cfgs.values()}
    assert len(common) == 1


def test_unknown_yaml_keys_are_errors(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "bad.yaml"
    p.write_text("name: x\nmodel_id: m\ntokenizer_name: t\nblock_size: 16\nblocksize: 16\n")
    with pytest.raises(ValueError, match="blocksize"):
        gen.load_config(p)
    p.write_text("- just a list\n")
    with pytest.raises(ValueError, match="mapping"):
        gen.load_config(p)


def test_cli_end_to_end(tmp_path, dataset, monkeypatch, capsys):
    pytest.importorskip("yaml")
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: FakeTok())
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(f"name: cli\nmodel_id: m\ntokenizer_name: fake\nblock_size: 16\n"
                        f"dataset: {dataset}\nn_conversations: 5\n")
    assert gen.main(["--config", str(cfg_path), "--out", str(tmp_path / "logs"),
                     "--num-layers", "24", "--num-kv-heads", "2", "--head-dim", "64",
                     "--dtype-bytes", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["real_value_bytes"] == 196_608
    assert (tmp_path / "logs" / "cli" / "view.jsonl").exists()


def test_cli_rejects_partial_architecture(tmp_path):
    with pytest.raises(SystemExit):
        gen.main(["--config", str(tmp_path / "x.yaml"), "--num-layers", "24"])
