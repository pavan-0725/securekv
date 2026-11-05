"""Tests for securekv.params (Phase T1)."""

from __future__ import annotations

import pytest

from securekv.params import (
    GCM_TAG_BYTES,
    KEY_BYTES,
    NONCE_BYTES,
    TOKEN_BYTES,
    RunConfig,
    TimingConfig,
    kv_block_bytes,
)


def _cfg(**kw):
    base = dict(name="r", model_id="m", tokenizer_name="tok", block_size=16)
    base.update(kw)
    return RunConfig(**base)


def test_constants_match_hmac_sha256_and_aes256_gcm():
    # D13: n = 256-bit labels, 256-bit keys, 96-bit nonces, 128-bit tags
    assert (KEY_BYTES, TOKEN_BYTES, NONCE_BYTES, GCM_TAG_BYTES) == (32, 32, 12, 16)


def test_defaults_match_the_plan():
    cfg = _cfg()
    assert cfg.granularity == "user"
    assert cfg.label_scheme == "keyed"
    assert cfg.decode_store == "end"
    assert cfg.value_size == 64
    assert cfg.store_partial_blocks is False
    assert cfg.timing == TimingConfig()
    assert cfg.timing.jitter == 0.1


def test_from_dict_round_trips_through_to_dict():
    cfg = _cfg(granularity="org", timing=TimingConfig(jitter=0.2))
    assert RunConfig.from_dict(cfg.to_dict()) == cfg


def test_from_dict_builds_nested_timing():
    cfg = RunConfig.from_dict(
        dict(name="r", model_id="m", tokenizer_name="t", block_size=256,
             timing={"think_time_mean": 5.0})
    )
    assert cfg.timing.think_time_mean == 5.0
    assert cfg.timing.decode_s_per_token == TimingConfig().decode_s_per_token


def test_unknown_config_keys_are_errors():
    with pytest.raises(ValueError, match="blocksize"):
        RunConfig.from_dict(dict(name="r", model_id="m", tokenizer_name="t", blocksize=16))
    with pytest.raises(ValueError, match="jiter"):
        TimingConfig.from_dict({"jiter": 0.1})


@pytest.mark.parametrize(
    "kw",
    [
        dict(block_size=0),
        dict(granularity="tenant"),
        dict(label_scheme="sha1"),
        dict(decode_store="never"),
        dict(value_size=-1),
        dict(n_conversations=0),
        dict(model_id=""),
    ],
)
def test_invalid_run_config_values_raise(kw):
    with pytest.raises(ValueError):
        _cfg(**kw)


def test_storing_partial_blocks_is_refused():
    # D4 / Proposal §6.1: a partial block's size would leak |x| mod B
    with pytest.raises(ValueError, match="D4"):
        _cfg(store_partial_blocks=True)


@pytest.mark.parametrize("kw", [dict(jitter=1.0), dict(jitter=-0.1),
                                dict(conv_arrival_rate=0), dict(decode_s_per_token=-1)])
def test_invalid_timing_values_raise(kw):
    with pytest.raises(ValueError):
        TimingConfig(**kw)


def test_kv_block_bytes_counts_keys_and_values():
    # Qwen2.5-0.5B: 24 layers, 2 KV heads, head_dim 64, bf16
    assert kv_block_bytes(num_layers=24, num_kv_heads=2, head_dim=64,
                          dtype_bytes=2, block_size=16) == 2 * 24 * 2 * 64 * 2 * 16


def test_kv_block_bytes_rejects_nonpositive_args():
    with pytest.raises(ValueError, match="head_dim"):
        kv_block_bytes(num_layers=1, num_kv_heads=1, head_dim=0, dtype_bytes=2, block_size=16)
