"""Compare read and storage costs on deterministic block-level traces."""

import hashlib
import json
import tempfile
from pathlib import Path

from securekv import OVERHEAD, Context, FolderStore, SecureKV, record

BLOCK_TOKENS = 4
MOCK_BYTES = 4096


# Give each block its own deterministic payload so incorrect reuse fails the check.
def value_for(context, block):
    return hashlib.shake_256(record(context, block, b"")).digest(MOCK_BYTES)


# Vary the branch count and include successful, nonempty-miss and empty-miss queries.
def workload(fanout):
    root = Context("synthetic", "mock-v1")
    shared = (1, 2, 3, 4)
    branches = [(10 + i,) * BLOCK_TOKENS for i in range(fanout)]
    tail = (90,) * BLOCK_TOKENS
    absent = (99,) * BLOCK_TOKENS
    parent = root.after(shared)
    entries = [
        (root, shared),
        *((parent, branch) for branch in branches),
        (parent.after(branches[0]), tail),
    ]
    prompts = [(shared, branch) for branch in branches] + [
        (shared, branches[0], tail),
        (shared, absent, tail),
        (shared, branches[-1], absent),
        (absent, shared),
    ]
    return root, [(p, b, value_for(p, b)) for p, b in entries], prompts


# Check each recovered payload and split traffic at the first failed lookup.
def measure(cache, root, entries, prompts, *, dictionary=False, capacity=None):
    index = {(context, block): value for context, block, value in entries}
    list_sizes = {}
    for context, _, _ in entries:
        list_sizes[context] = list_sizes.get(context, 0) + 1
    stored = sum(event.size for _, group in cache.store.trace for event in group)
    sizes = {len(record(*entry)) + OVERHEAD for entry in entries}
    assert len(sizes) == 1
    record_bytes = sizes.pop()
    expected_slots = len(entries) if capacity is None else len(list_sizes) * capacity
    assert stored == expected_slots * record_bytes
    assert stored == sum(file.stat().st_size for file in cache.store.path.iterdir())
    hits = lookups = hit_bytes = miss_bytes = hit_records = miss_records = 0
    response_counts = {}
    for prompt in prompts:
        context = root
        expected = []
        for block in prompt:
            value = index.get((context, block))
            count = list_sizes.get(context, 0)
            expected.append((value, count))
            if value is None:
                break
            context = context.after(block)
        start = len(cache.store.trace)
        recovered = cache.recover(root, prompt)
        if recovered != [value for value, _ in expected if value is not None]:
            raise AssertionError("Cache returned incorrect payloads")
        for (value, true_count), (_, group) in zip(
            expected, cache.store.trace[start:], strict=True
        ):
            lookups += 1
            count = len(group)
            byte_count = sum(event.size for event in group)
            assert byte_count == count * record_bytes
            if dictionary:
                wanted = int(value is not None)
            else:
                wanted = (capacity or true_count) if true_count else 0
                response_counts.setdefault(true_count, set()).add(count)
            if count != wanted:
                raise AssertionError("Unexpected number of records fetched")
            if value is None:
                miss_records += count
                miss_bytes += byte_count
            else:
                hits += 1
                hit_records += count
                hit_bytes += byte_count
    return {
        "hits": hits,
        "lookups": lookups,
        "hit_rate": hits / lookups,
        "recovered_bytes_match": True,
        "stored_bytes": stored,
        "bytes_on_hits": hit_bytes,
        "fetched_bytes": hit_bytes + miss_bytes,
        "records_on_hits": hit_records,
        "records_on_first_misses": miss_records,
        "bytes_on_first_misses": miss_bytes,
        "true_list_size_to_response_counts": {
            count: sorted(response_counts[count]) for count in sorted(response_counts)
        },
    }


# Build separate stores for the same logical cache and use one common record size.
def run(directory):
    results = []
    for fanout in (2, 5, 8):
        root, entries, prompts = workload(fanout)
        size = max(len(record(*entry)) for entry in entries)
        for capacity in sorted({fanout, 8, fanout * 2}):
            path = directory / f"{fanout}-{capacity}"
            path.mkdir()
            configs = {}
            for name in ("dictionary", "multimap"):
                cache = SecureKV(
                    FolderStore(path / name),
                    dictionary=name == "dictionary",
                    record_size=size,
                )
                for entry in entries:
                    cache.add(*entry)
                configs[name] = measure(
                    cache, root, entries, prompts, dictionary=name == "dictionary"
                )
            padded = SecureKV.padded_snapshot(
                path / "padded", entries, capacity=capacity, record_size=size
            )
            configs["padded"] = measure(
                padded, root, entries, prompts, capacity=capacity
            )
            baseline = configs["dictionary"]
            for config in configs.values():
                for metric in ("stored_bytes", "fetched_bytes"):
                    config[f"{metric}_ratio"] = round(
                        config[metric] / baseline[metric], 6
                    )
            results.append(
                {
                    "continuations_at_shared_prefix": fanout,
                    "padding_capacity": capacity,
                    "plaintext_record_bytes": size,
                    "encrypted_record_bytes": size + OVERHEAD,
                    "configurations": configs,
                }
            )
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(
        dir=Path.cwd(), prefix="securekv-synthetic-"
    ) as directory:
        print(json.dumps(run(Path(directory)), indent=2))
