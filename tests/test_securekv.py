"""Tests for Sections 4.5, 5.2 (Lemma 1) and 5.6 of the proposal."""

import os

import pytest

from securekv import Client, Server, pibas, records
from securekv.encoding import enc_context

D, MU, B = "user0", "test-model", 4


def build(tmp_path, mode, P=None):
    """The running example of Section 1.1: A B C D / E F G H / I J K L."""
    c = Client(Server(tmp_path / mode), mode=mode, P=P)
    ABCD, EFGH, IJKL = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
    c.add(D, MU, [], ABCD, b"v_ABCD" * 10)
    c.add(D, MU, ABCD, EFGH, b"v_EFGH" * 10)
    c.add(D, MU, ABCD, IJKL, b"v_IJKL" * 10)
    c.publish()
    return c, ABCD, EFGH, IJKL


@pytest.mark.parametrize("mode,P", [("dictionary", None), ("multimap", None), ("padded", 4)])
def test_lemma1_correctness(tmp_path, mode, P):
    c, ABCD, EFGH, IJKL = build(tmp_path, mode, P)
    assert c.next(D, MU, [], ABCD) == b"v_ABCD" * 10
    assert c.next(D, MU, ABCD, EFGH) == b"v_EFGH" * 10
    assert c.next(D, MU, ABCD, IJKL) == b"v_IJKL" * 10
    # A block that was never saved is a miss.
    assert c.next(D, MU, ABCD, [13, 14, 15, 16]) is None
    # Multi-block reuse stops at the first miss.
    assert c.lookup(D, MU, ABCD + EFGH, B) == [b"v_ABCD" * 10, b"v_EFGH" * 10]
    assert c.lookup(D, MU, ABCD + [0, 0, 0, 0] + EFGH, B) == [b"v_ABCD" * 10]
    # Different sharing domain or model settings never reuse the cache.
    assert c.next("user1", MU, [], ABCD) is None
    assert c.next(D, "other-model", [], ABCD) is None


def test_index_entries_are_64_bytes(tmp_path):
    c, *_ = build(tmp_path, "multimap")
    gamma = (c.server.root / "index.bin").read_bytes()
    assert pibas.ENTRY_LEN == 64
    assert len(gamma) == 3 * 64  # N = 3 records
    labels = [gamma[i:i + 32] for i in range(0, len(gamma), 64)]
    assert labels == sorted(labels)


def test_search_matches_pibas(tmp_path):
    """Search returns DB(p) and stops at the first missing label."""
    K = os.urandom(32)
    p, q = enc_context(D, MU, []), enc_context(D, MU, [1, 2, 3, 4])
    ids_p = [os.urandom(16) for _ in range(3)]
    ids_q = [os.urandom(16)]
    index = pibas.load_index(pibas.setup(K, {p: ids_p, q: ids_q}))
    assert pibas.search(index, *pibas.token(K, p)) == ids_p
    assert pibas.search(index, *pibas.token(K, q)) == ids_q
    assert pibas.search(index, *pibas.token(K, b"unseen")) == []
    assert pibas.search(index, *pibas.token(os.urandom(32), p)) == []


def test_fresh_keys_per_snapshot(tmp_path):
    c, ABCD, *_ = build(tmp_path, "multimap")
    K_old, gamma_old = c._K, (c.server.root / "index.bin").read_bytes()
    c.publish()
    assert c._K != K_old
    assert (c.server.root / "index.bin").read_bytes() != gamma_old
    assert c.next(D, MU, [], ABCD) == b"v_ABCD" * 10


def test_response_volume(tmp_path):
    for mode, P, expected in [("dictionary", None, 1), ("multimap", None, 2), ("padded", 4, 4)]:
        c, ABCD, EFGH, _ = build(tmp_path, mode, P)
        c.next(D, MU, ABCD, EFGH)
        assert c.server.search_volumes() == [expected]


def test_padding_records_same_length(tmp_path):
    c, *_ = build(tmp_path, "padded", P=4)
    sizes = {f.stat().st_size for f in (c.server.root / "records").iterdir()}
    assert len(sizes) == 1
    assert len(list((c.server.root / "records").iterdir())) == 8  # 2 lists x P


def test_padding_capacity_exceeded(tmp_path):
    with pytest.raises(ValueError):
        build(tmp_path, "padded", P=1)


def test_modified_record_rejected(tmp_path):
    c, ABCD, EFGH, _ = build(tmp_path, "multimap")
    for f in (c.server.root / "records").iterdir():
        data = bytearray(f.read_bytes())
        data[-1] ^= 1
        f.write_bytes(bytes(data))
    assert c.next(D, MU, ABCD, EFGH) is None
    assert c.stats.rejected == 2


def test_misplaced_record_rejected(tmp_path):
    """Swapping two record files fails authentication (id is associated data)."""
    c, ABCD, EFGH, IJKL = build(tmp_path, "multimap")
    files = sorted((c.server.root / "records").iterdir())
    a, b = files[0].read_bytes(), files[1].read_bytes()
    files[0].write_bytes(b)
    files[1].write_bytes(a)
    results = [c.next(D, MU, [], ABCD), c.next(D, MU, ABCD, EFGH), c.next(D, MU, ABCD, IJKL)]
    assert sum(r is None for r in results) >= 1
    assert c.stats.rejected >= 2  # each swapped file fails every time it is fetched


def test_record_from_other_context_rejected():
    """A record sealed for one context does not open under another."""
    KE, rid = os.urandom(32), os.urandom(16)
    blob = records.seal(KE, rid, enc_context(D, MU, []), [1, 2, 3, 4], b"kv")
    assert records.open_record(KE, rid, blob, enc_context(D, MU, [9])) is None
    assert records.open_record(KE, rid, blob, enc_context(D, MU, []))[2] == b"kv"


def test_missing_record_is_cache_miss(tmp_path):
    c, ABCD, *_ = build(tmp_path, "multimap")
    for f in (c.server.root / "records").iterdir():
        f.unlink()
    assert c.next(D, MU, [], ABCD) is None
    assert c.lookup(D, MU, ABCD, B) == []
    assert c.stats.missing == 2  # one per Next call
