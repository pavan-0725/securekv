"""Tests for securekv.labels (Phase T3): Lemma 2 properties and Theorem 6."""

from __future__ import annotations

import hashlib
import hmac
import random

import pytest

from securekv.labels import (
    KeyedChain,
    LabelScheme,
    UnkeyedChain,
    encode,
    make_label_scheme,
    pack_tokens,
)

B = 16
D, MU = "user-0", "Qwen/Qwen2.5-0.5B-Instruct"
K1 = bytes(range(32))
K1_OTHER = bytes(range(1, 33))


def _tokens(n: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(150_000) for _ in range(n)]


@pytest.fixture(params=["keyed", "unkeyed"])
def scheme(request) -> LabelScheme:
    return make_label_scheme(request.param, K1)


# --- encoding <.> (D14) ---


def test_encode_layout_is_tag_then_length_prefixed_fields():
    assert encode(1, b"ab", b"") == b"\x01" + b"\x00\x00\x00\x02ab" + b"\x00\x00\x00\x00"


def test_encoding_is_unambiguous_across_field_boundaries():
    assert encode(1, b"ab", b"c") != encode(1, b"a", b"bc")


def test_encoding_separates_tags():
    assert encode(0, b"x", b"y") != encode(1, b"x", b"y")


@pytest.mark.parametrize("tag", [-1, 256, True, 1.0])
def test_encode_rejects_bad_tags(tag):
    with pytest.raises(ValueError, match="tag"):
        encode(tag, b"x")


def test_encode_rejects_non_bytes_fields():
    with pytest.raises(ValueError, match="field 1"):
        encode(0, b"x", "y")


def test_pack_tokens_is_big_endian_uint32():
    assert pack_tokens([1, 2**32 - 1]) == b"\x00\x00\x00\x01\xff\xff\xff\xff"


@pytest.mark.parametrize("bad", [-1, 2**32, True, 3.0])
def test_invalid_tokens_raise(bad, scheme):
    with pytest.raises(ValueError, match="token"):
        pack_tokens([0, bad])
    with pytest.raises(ValueError, match="token"):
        scheme.chain(D, MU, [0] * B + [bad] + [0] * (B - 1), B)


def test_invalid_token_in_ignored_partial_block_still_raises(scheme):
    with pytest.raises(ValueError, match="token"):
        scheme.chain(D, MU, [0] * B + [-1], B)


# --- the construction itself (Proposal §5) ---


def test_keyed_chain_matches_the_proposal_formula():
    # t_0 = HMAC(K1, <0, d, mu>), t_1 = HMAC(K1, <1, t_0, block_1>)
    z = _tokens(B)
    t0 = hmac.new(K1, encode(0, D.encode(), MU.encode()), hashlib.sha256).digest()
    t1 = hmac.new(K1, encode(1, t0, pack_tokens(z)), hashlib.sha256).digest()
    kc = KeyedChain(K1)
    assert kc.start(D, MU) == t0
    assert kc.chain(D, MU, z, B) == [t1]


def test_unkeyed_chain_is_plain_sha256_with_the_same_structure():
    z = _tokens(B)
    t0 = hashlib.sha256(encode(0, D.encode(), MU.encode())).digest()
    t1 = hashlib.sha256(encode(1, t0, pack_tokens(z))).digest()
    assert UnkeyedChain().chain(D, MU, z, B) == [t1]


def test_chain_is_deterministic_and_outputs_32_bytes(scheme):
    z = _tokens(5 * B)
    labels = scheme.chain(D, MU, z, B)
    assert labels == scheme.chain(D, MU, list(z), B)
    assert labels == scheme.chain(D, MU, tuple(z), B)
    assert all(isinstance(t, bytes) and len(t) == 32 for t in labels)


@pytest.mark.parametrize("n", [0, 1, B - 1, B, B + 1, 3 * B, 3 * B + 7])
def test_chain_has_one_label_per_full_block(scheme, n):
    assert len(scheme.chain(D, MU, _tokens(n), B)) == n // B


def test_short_sequence_has_no_labels(scheme):
    assert scheme.chain(D, MU, _tokens(B - 1), B) == []


def test_trailing_partial_block_is_ignored(scheme):
    # D4: tokens 41..47 never form a block, so they cannot change any label
    z = _tokens(48)
    assert scheme.chain(D, MU, z[:40], B) == scheme.chain(D, MU, z[:47], B)
    assert len(scheme.chain(D, MU, z[:47], B)) == 2


def test_chain_is_computed_incrementally_one_call_per_block(monkeypatch):
    kc = KeyedChain(K1)
    calls = []
    real_f = kc._f
    monkeypatch.setattr(kc, "_f", lambda msg: calls.append(msg) or real_f(msg))
    kc.chain(D, MU, _tokens(4 * B), B)
    assert len(calls) == 1 + 4  # t_0, then one PRF call per block


def test_step_extends_a_chain():
    z = _tokens(3 * B)
    kc = KeyedChain(K1)
    two = kc.chain(D, MU, z[: 2 * B], B)
    assert kc.step(two[-1], z[2 * B:]) == kc.chain(D, MU, z, B)[-1]


# --- prefix closure: labels encode the block-prefix trie (Proposition 1) ---


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
def test_sequences_sharing_k_blocks_share_exactly_k_labels(scheme, k):
    a = _tokens(5 * B, seed=1)
    b = list(a)
    # change one token in block k+1 and keep everything after it identical:
    # later labels must still differ, because each t_j depends on the whole prefix
    b[k * B] = (b[k * B] + 1) % 2**32
    la, lb = scheme.chain(D, MU, a, B), scheme.chain(D, MU, b, B)
    assert la[:k] == lb[:k]
    assert all(x != y for x, y in zip(la[k:], lb[k:]))


def test_identical_block_at_different_positions_gets_different_labels(scheme):
    block = _tokens(B)
    labels = scheme.chain(D, MU, block * 3, B)
    assert len(set(labels)) == 3


# --- domain and key separation (Corollary 5, Lemma 2) ---


def test_different_domains_give_disjoint_chains(scheme):
    z = _tokens(4 * B)
    assert set(scheme.chain("user-0", MU, z, B)).isdisjoint(scheme.chain("user-1", MU, z, B))


def test_different_models_give_disjoint_chains(scheme):
    z = _tokens(4 * B)
    assert set(scheme.chain(D, "model-a", z, B)).isdisjoint(scheme.chain(D, "model-b", z, B))


def test_domain_and_model_cannot_be_shifted_into_each_other(scheme):
    # without length prefixes, ("ab", "c") and ("a", "bc") would collide in t_0
    assert scheme.start("ab", "c") != scheme.start("a", "bc")


def test_different_keys_give_disjoint_chains():
    z = _tokens(4 * B)
    assert set(KeyedChain(K1).chain(D, MU, z, B)).isdisjoint(
        KeyedChain(K1_OTHER).chain(D, MU, z, B)
    )


def test_keyed_and_unkeyed_differ_on_the_same_input():
    z = _tokens(4 * B)
    assert set(KeyedChain(K1).chain(D, MU, z, B)).isdisjoint(UnkeyedChain().chain(D, MU, z, B))


# --- argument validation ---


@pytest.mark.parametrize("k1", [b"", bytes(31), bytes(33), "k" * 32, None])
def test_wrong_key_length_raises(k1):
    with pytest.raises(ValueError, match="K1"):
        make_label_scheme("keyed", k1)


def test_unknown_scheme_name_raises():
    with pytest.raises(ValueError, match="sha1"):
        make_label_scheme("sha1", K1)


def test_unkeyed_scheme_ignores_k1():
    assert isinstance(make_label_scheme("unkeyed", None), UnkeyedChain)


@pytest.mark.parametrize("bad_B", [0, -16, True, 16.0])
def test_bad_block_size_raises(scheme, bad_B):
    with pytest.raises(ValueError, match="B must"):
        scheme.chain(D, MU, _tokens(32), bad_B)


def test_step_rejects_a_malformed_previous_token(scheme):
    with pytest.raises(ValueError, match="t_prev"):
        scheme.step(b"short", _tokens(B))


def test_both_schemes_satisfy_the_protocol():
    assert isinstance(KeyedChain(K1), LabelScheme)
    assert isinstance(UnkeyedChain(), LabelScheme)


def test_keyed_chain_repr_hides_the_key():
    assert K1.hex() not in repr(KeyedChain(K1))


# --- Theorem 6, executable: offline prompt confirmation ---


def _server_stores(scheme: LabelScheme, secret: list[int]) -> set[bytes]:
    """The label tokens a server holds after the client cached `secret`."""
    return set(scheme.chain(D, MU, secret, B))


def _attacker_confirms(attacker: LabelScheme, stored: set[bytes], candidate: list[int]) -> bool:
    """Recompute the candidate prefix's deepest label and test membership.

    d and mu are public (tenant names and the model are engine configuration).
    """
    labels = attacker.chain(D, MU, candidate, B)
    return bool(labels) and labels[-1] in stored


SECRET = _tokens(3 * B + 5, seed=42)
RIGHT_GUESS = SECRET[: 2 * B]
WRONG_GUESS = SECRET[:B] + _tokens(B, seed=7)


def test_theorem6_unkeyed_labels_confirm_a_guessed_prefix():
    # Theorem 6: with a public hash the attacker needs no secret to test a guess
    stored = _server_stores(UnkeyedChain(), SECRET)
    assert _attacker_confirms(UnkeyedChain(), stored, RIGHT_GUESS)
    assert not _attacker_confirms(UnkeyedChain(), stored, WRONG_GUESS)


def test_theorem6_keyed_labels_defeat_the_same_attack():
    # Lemma 2: without K1 the stored tokens look random, so the guess is not found
    stored = _server_stores(KeyedChain(K1), SECRET)
    assert not _attacker_confirms(UnkeyedChain(), stored, RIGHT_GUESS)


def test_theorem6_attacker_with_a_wrong_key_cannot_confirm():
    stored = _server_stores(KeyedChain(K1), SECRET)
    assert not _attacker_confirms(KeyedChain(K1_OTHER), stored, RIGHT_GUESS)
    # sanity: the attack itself works once the right key is known
    assert _attacker_confirms(KeyedChain(K1), stored, RIGHT_GUESS)
