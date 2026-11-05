"""Tests for securekv.client (Phase T6): Put/Get, Theorem 4 and Corollary 5."""

from __future__ import annotations

import random

import pytest

from securekv.client import Client
from securekv.labels import KeyedChain, UnkeyedChain
from securekv.store import MaliciousServer, Server
from securekv.viewlog import ViewLogWriter, read_view

B = 16
MU = "model"
K1 = bytes(range(32))
K2 = bytes(range(32, 64))


def _tokens(n: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(150_000) for _ in range(n)]


@pytest.fixture
def view_path(tmp_path):
    return tmp_path / "view.jsonl"


@pytest.fixture(params=["keyed", "unkeyed"])
def setup(request, view_path):
    """A client on a MaliciousServer; both schemes, since AD binding is independent of K1."""
    with ViewLogWriter(view_path) as w:
        server = MaliciousServer(w)
        yield Client.create(request.param, server, k1=K1, k2=K2), server


# --- Put/Get end to end (Proposal §5) ---


def test_put_then_get_returns_the_value(setup):
    client, _ = setup
    (tok,) = client.labels("u0", MU, _tokens(B), B)
    client.put(tok, b"v" * 64, 0.0)
    assert client.get(tok, 1.0) == b"v" * 64


def test_get_of_unknown_label_is_a_miss(setup):
    client, _ = setup
    (tok,) = client.labels("u0", MU, _tokens(B), B)
    assert client.get(tok, 0.0) is None


def test_labels_are_the_scheme_chain(setup):
    client, _ = setup
    z = _tokens(3 * B + 4)
    assert client.labels("u0", MU, z, B) == client.scheme.chain("u0", MU, z, B)
    assert len(client.labels("u0", MU, z, B)) == 3


def test_each_operation_logs_one_event_with_ciphertext_size(setup, view_path):
    client, server = setup
    (tok,) = client.labels("u0", MU, _tokens(B), B)
    client.get(tok, 0.0)
    client.put(tok, bytes(64), 1.0)
    client.get(tok, 2.0)
    server.view.close()
    evs = list(read_view(view_path))
    assert [(e.op, e.label_id, e.size, e.found) for e in evs] == [
        ("get", 0, None, False), ("put", 0, 64 + 16, None), ("get", 0, None, True)
    ]


# --- Theorem 4: substitution within a domain ---


def test_same_domain_same_length_swap_is_rejected(setup):
    # Theorem 4. This is exactly the LMCache substitution of Proposition 7,
    # item 2: two labels of one tenant, equal-length values, records exchanged
    client, server = setup
    t1, t2 = client.labels("u0", MU, _tokens(2 * B), B)
    client.put(t1, b"A" * 64, 0.0)
    client.put(t2, b"B" * 64, 0.0)
    server.swap(t1, t2)
    assert client.get(t1, 1.0) is None
    assert client.get(t2, 1.0) is None


def test_swap_across_conversations_of_one_tenant_is_rejected(setup):
    # "different conversations of the same tenant" (Proposition 7, item 2)
    client, server = setup
    (a,) = client.labels("u0", MU, _tokens(B, seed=1), B)
    (b,) = client.labels("u0", MU, _tokens(B, seed=2), B)
    client.put(a, b"A" * 64, 0.0)
    client.put(b, b"B" * 64, 0.0)
    server.swap(a, b)
    assert client.get(a, 1.0) is None and client.get(b, 1.0) is None


def test_record_sealed_under_another_key_is_rejected(view_path):
    # a record from another client (other K2) never verifies, even for the same label
    with ViewLogWriter(view_path) as w:
        server = Server(w)
        alice = Client.create("keyed", server, k1=K1, k2=K2)
        mallory = Client.create("keyed", server, k1=K1)  # same labels, fresh K2
        (tok,) = alice.labels("u0", MU, _tokens(B), B)
        mallory.put(tok, b"evil" * 16, 0.0)
        assert alice.get(tok, 1.0) is None


def test_malformed_record_from_server_is_a_miss(setup):
    # §4.1: a malicious server may return arbitrary records
    client, server = setup
    (tok,) = client.labels("u0", MU, _tokens(B), B)
    client.put(tok, b"v" * 64, 0.0)
    for bad in [(b"short", b"x" * 80), (b"n" * 12,), ("n" * 12, b"x" * 80), b"blob"]:
        server._records[tok] = bad
        assert client.get(tok, 1.0) is None


# --- Corollary 5: domain isolation ---


def test_cross_domain_copy_is_rejected(setup):
    # Corollary 5: the same prefix in another domain has a different label, and
    # a record copied there does not verify because AD = that label
    client, server = setup
    z = _tokens(B)
    (t_d1,) = client.labels("org-1", MU, z, B)
    (t_d2,) = client.labels("org-2", MU, z, B)
    assert t_d1 != t_d2
    client.put(t_d1, b"secret-of-org-1" + bytes(49), 0.0)
    server.copy(t_d1, t_d2)
    assert client.get(t_d2, 1.0) is None
    # the original entry is untouched
    assert client.get(t_d1, 1.0) == b"secret-of-org-1" + bytes(49)


# --- Rollback remark (§7.3): integrity is not freshness ---


def test_replaying_an_older_record_for_the_same_label_is_accepted(setup):
    client, server = setup
    (tok,) = client.labels("u0", MU, _tokens(B), B)
    scratch = b"\x00" * 32  # where the server stashes the old record
    client.put(tok, b"old" + bytes(61), 0.0)
    server.copy(tok, scratch)
    client.put(tok, b"new" + bytes(61), 1.0)
    assert client.get(tok, 2.0) == b"new" + bytes(61)
    server.copy(scratch, tok)  # roll back
    # accepted: it was genuinely stored under this label before
    assert client.get(tok, 3.0) == b"old" + bytes(61)


# --- construction ---


def test_create_draws_fresh_keys_when_not_given(view_path):
    with ViewLogWriter(view_path) as w:
        a = Client.create("keyed", Server(w))
        b = Client.create("keyed", Server(w))
        z = _tokens(B)
        assert a.labels("u0", MU, z, B) != b.labels("u0", MU, z, B)


def test_create_with_given_keys_is_reproducible(view_path):
    with ViewLogWriter(view_path) as w:
        a = Client.create("keyed", Server(w), k1=K1, k2=K2)
        z = _tokens(B)
        assert a.labels("u0", MU, z, B) == KeyedChain(K1).chain("u0", MU, z, B)


def test_create_unkeyed_uses_public_labels(view_path):
    with ViewLogWriter(view_path) as w:
        c = Client.create("unkeyed", Server(w))
        assert isinstance(c.scheme, UnkeyedChain)


@pytest.mark.parametrize(
    "kw",
    [dict(label_scheme="sha1"), dict(label_scheme="keyed", k1=bytes(16)),
     dict(label_scheme="keyed", k2=bytes(16))],
)
def test_bad_construction_raises(view_path, kw):
    with ViewLogWriter(view_path) as w:
        with pytest.raises(ValueError):
            Client.create(server=Server(w), **kw)


def test_constructor_rejects_a_non_scheme(view_path):
    with ViewLogWriter(view_path) as w:
        with pytest.raises(ValueError, match="LabelScheme"):
            Client(object(), K2, Server(w))


def test_repr_hides_keys(view_path):
    with ViewLogWriter(view_path) as w:
        r = repr(Client.create("keyed", Server(w), k1=K1, k2=K2))
        assert K1.hex() not in r and K2.hex() not in r
