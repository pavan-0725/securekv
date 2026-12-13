"""Exercise real folder operations, including files a server could alter."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from leakage import leakage, simulate
from securekv import (
    MAX_WRITES,
    Context,
    FolderStore,
    IntegrityError,
    MissingRecord,
    SecureKV,
    record,
)


class SecureKVTests(unittest.TestCase):
    # Each test gets fresh keys and an isolated storage folder.
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory(dir=Path.cwd())))
        self.store = FolderStore(self.directory / "storage")
        self.cache = SecureKV(self.store)
        self.root = Context("alice", "model-v1")
        self.a = (1, 2)
        self.b = (3, 4)

    # Locate a ciphertext through the same write trace the server sees.
    def last_file(self):
        return self.store.path / self.store.trace[-1][1][0].address.hex()

    # Check that duplicate writes and empty searches still appear as operation groups.
    def test_duplicate_and_empty_groups(self):
        self.assertTrue(self.cache.add(self.root, self.a, b"first"))
        self.assertFalse(self.cache.add(self.root, self.a, b"replacement"))
        self.assertEqual(self.store.trace[-1], ("add", ()))
        self.assertEqual(self.cache.search(Context("bob", "model-v1")), {})
        self.assertEqual(self.cache.search(Context("alice", "model-v2")), {})
        self.assertEqual(self.store.trace[-1], ("search", ()))
        self.assertEqual(self.cache.next(self.root, self.a), b"first")

    # A hit or miss at a nonempty label should fetch the same addresses in the same order.
    def test_next_reads_whole_list(self):
        self.cache.add(self.root, self.a, b"a")
        self.cache.add(self.root, self.b, b"b")
        self.assertEqual(self.cache.next(self.root, self.a), b"a")
        hit = self.store.trace[-1]
        self.assertEqual(self.cache.next(self.root, self.b), b"b")
        self.assertEqual(self.store.trace[-1], hit)
        self.assertIsNone(self.cache.next(self.root, (5, 6)))
        self.assertEqual(self.store.trace[-1], hit)

    # Cache recovery must stop before trying a block that follows a miss.
    def test_recover_stops_at_gap(self):
        self.cache.add(self.root, self.a, b"")
        self.cache.add(self.root.after(self.a).after(self.b), self.a, b"later")
        self.store.trace.clear()
        self.assertEqual(self.cache.recover(self.root, (self.a, self.b, self.a)), [b""])
        self.assertEqual(len(self.store.trace), 2)

    # Changing the tag must fail even when the selected continuation is intact.
    def test_tampering_rejects_whole_list(self):
        self.cache.add(self.root, self.a, b"a")
        self.cache.add(self.root, self.b, b"b")
        target = self.last_file()
        blob = target.read_bytes()
        target.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        with self.assertRaisesRegex(IntegrityError, "failed authentication"):
            self.cache.next(self.root, self.a)
        self.assertEqual(len(self.store.trace[-1][1]), 2)

    # Copying a valid ciphertext to a different slot or label must fail authentication.
    def test_ciphertext_cannot_move(self):
        self.cache.add(self.root, self.a, b"same-size-a")
        blob = self.last_file().read_bytes()
        other = Context("alice", "model-v2")
        for context in (self.root, other):
            with self.subTest(context=context):
                self.cache.add(context, self.b, b"same-size-b")
                self.last_file().write_bytes(blob)
                with self.assertRaisesRegex(IntegrityError, "failed authentication"):
                    self.cache.search(context)

    # An omitted file invalidates the search and an original file can be replayed.
    def test_missing_file_and_replay(self):
        self.cache.add(self.root, self.a, b"a")
        target = self.last_file()
        original = target.read_bytes()
        target.unlink()
        with self.assertRaises(MissingRecord):
            self.cache.search(self.root)
        self.assertIsNone(self.cache.next(self.root, self.a))
        target.write_bytes(original)
        self.assertEqual(self.cache.next(self.root, self.a), b"a")

    # A server cannot hide a corrupted sibling by omitting another file.
    def test_missing_file_does_not_hide_corruption(self):
        self.cache.add(self.root, self.a, b"a")
        missing = self.last_file()
        self.cache.add(self.root, self.b, b"b")
        corrupted = self.last_file()
        missing.unlink()
        blob = corrupted.read_bytes()
        corrupted.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        with self.assertRaisesRegex(IntegrityError, "failed authentication"):
            self.cache.next(self.root, self.a)
        self.assertEqual(
            [event.size for event in self.store.trace[-1][1]], [0, len(blob)]
        )

    # Padded searches authenticate dummy records before returning real values.
    def test_padded_search_rejects_corrupted_dummy(self):
        entry = (self.root, self.a, b"a")
        cache = SecureKV.padded_snapshot(
            self.directory / "padded",
            [entry],
            capacity=2,
            record_size=len(record(*entry)),
        )
        address = cache._address(self.root, 1).hex()
        path = cache.store.path / address
        blob = path.read_bytes()
        path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        with self.assertRaisesRegex(IntegrityError, "failed authentication"):
            cache.next(self.root, self.a)
        self.assertEqual(len(cache.store.trace[-1][1]), 2)

    # An exact lookup uses one full-prefix address and reads nothing on a miss.
    def test_dictionary(self):
        store = FolderStore(self.directory / "dictionary")
        cache = SecureKV(store, dictionary=True)
        cache.add(self.root, self.a, b"a")
        cache.add(self.root, self.b, b"b")
        self.assertEqual(cache.next(self.root, self.b), b"b")
        self.assertEqual(len(store.trace[-1][1]), 1)
        self.assertIsNone(cache.next(self.root.after(self.a), self.b))
        self.assertEqual(store.trace[-1], ("search", ()))

    # A static snapshot reads every dummy at the same size as the real records.
    def test_padding_capacity_and_seal(self):
        child = self.root.after(self.a)
        entries = [
            (self.root, self.a, b"a"),
            (child, self.a, b"a"),
            (child, self.b, b"b"),
        ]
        size = max(len(record(*entry)) for entry in entries)
        path = self.directory / "padded"
        with self.assertRaisesRegex(ValueError, "capacity"):
            SecureKV.padded_snapshot(path, entries, capacity=1, record_size=size)
        self.assertFalse(path.exists())
        cache = SecureKV.padded_snapshot(path, entries, capacity=3, record_size=size)
        self.assertEqual(len(cache.store.trace), 6)
        addresses = [group[0].address for _, group in cache.store.trace]
        self.assertEqual(addresses, sorted(addresses))
        for i, address in enumerate(addresses):
            self.assertEqual(
                (path / address.hex()).read_bytes()[:12], i.to_bytes(12, "big")
            )
        for context, real_count in ((self.root, 1), (child, 2)):
            self.assertEqual(len(cache.search(context)), real_count)
            group = cache.store.trace[-1][1]
            self.assertEqual([event.size for event in group], [size + 28] * 3)
        self.assertEqual(cache.search(child.after(self.b)), {})
        self.assertEqual(cache.store.trace[-1], ("search", ()))
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            cache.add(self.root, self.a, b"a")

    # Collision handling must preserve the original file and stop the run.
    def test_collision_aborts(self):
        with patch.object(self.cache, "_address", return_value=bytes(32)):
            self.cache.add(self.root, self.a, b"a")
            target = self.last_file()
            before = target.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "collision"):
                self.cache.add(self.root, self.b, b"b")
            self.assertEqual(target.read_bytes(), before)
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                self.cache.search(self.root)

    # Nonces must advance on writes and stop at the configured per-key limit.
    def test_nonce_counter_and_limit(self):
        for nonce, block in enumerate((self.a, self.b)):
            self.cache.add(self.root, block, b"")
            self.assertEqual(
                self.last_file().read_bytes()[:12], nonce.to_bytes(12, "big")
            )
        with (
            patch.object(self.cache, "_counter", MAX_WRITES),
            self.assertRaisesRegex(RuntimeError, "write limit"),
        ):
            self.cache.add(self.root, (9,), b"")
        self.assertEqual(len(self.store.trace), 2)

    # The simulator must preserve empty groups, lengths, and exact read replays.
    def test_simulator(self):
        self.cache.search(self.root)
        self.cache.add(self.root, self.a, b"a")
        self.cache.add(self.root, self.b, b"longer")
        self.cache.add(self.root, self.a, b"duplicate")
        self.cache.next(self.root, self.b)
        self.cache.next(self.root, self.a)
        observed = list(leakage(self.store.trace))
        ideal = list(simulate(observed))
        self.assertEqual(ideal[0], ("search", ()))
        self.assertEqual(ideal[3], ("add", ()))
        self.assertEqual(ideal[-2], ideal[-1])
        self.assertNotEqual(ideal[1][1][0][1], ideal[2][1][0][1])
        for (_, writes), (_, reads) in zip(ideal[1:3], observed[1:3], strict=True):
            self.assertEqual(len(writes[0][2]), reads[0][2])
        self.assertEqual(ideal[1][1][0][1:], ideal[-1][1][0][1:])
        self.assertEqual(ideal[2][1][0][1:], ideal[-1][1][1][1:])

    def test_fixed_depth_independent_size(self):
        self.assertEqual(
            len(record(self.root, self.a, b"x")),
            len(record(self.root.after(self.b), self.a, b"x")),
        )

    def test_repair_uses_fresh_slot(self):
        for damage in ("delete", "modify"):
            with self.subTest(damage=damage):
                context = Context(damage, "model")
                self.cache.add(context, self.a, b"a")
                old = self.last_file()
                original = old.read_bytes()
                self.cache.add(context, self.b, b"b")
                if damage == "delete":
                    old.unlink()
                    self.assertIsNone(self.cache.next(context, self.a))
                else:
                    old.write_bytes(b"broken")
                    with self.assertRaises(IntegrityError):
                        self.cache.search(context)
                self.assertTrue(self.cache.add(context, self.a, b"a"))
                self.assertNotEqual(old, self.last_file())
                old.write_bytes(original)
                self.assertEqual(
                    self.cache.search(context), {self.a: b"a", self.b: b"b"}
                )
                self.assertNotIn(
                    old.name, [e.address.hex() for e in self.store.trace[-1][1]]
                )
                self.assertFalse(self.cache.add(context, self.a, b"a"))
