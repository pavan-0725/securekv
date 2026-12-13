"""Measure padding on a skewed cache and restore longer Qwen3 prefixes."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from experiments import measure, value_for
from securekv import Context, FolderStore, SecureKV, record


# Keep the cache fixed while shifting traffic between a small and large list.
def skewed(directory):
    root = Context("synthetic", "mock-v1")
    parents = [(token,) * 4 for token in range(1, 33)]
    sizes = [1] * 24 + [4] * 6 + [16, 32]
    children = [(token,) * 4 for token in range(100, 132)]
    pairs = [(root, parent) for parent in parents]
    for parent, size in zip(parents, sizes, strict=True):
        pairs.extend((root.after(parent), block) for block in children[:size])
    entries = [(context, block, value_for(context, block)) for context, block in pairs]
    size = max(len(record(*entry)) for entry in entries)

    queries = {}
    for name, hot in (("small_list_hot", parents[0]), ("large_list_hot", parents[-1])):
        # Both traces have 256 fully cached prompts and two prompts with misses.
        queries[name] = (
            [(hot, children[0])] * 224
            + [(parent, children[0]) for parent in parents]
            + [(hot, (999,) * 4), ((999,) * 4,)]
        )

    results = {}
    for name in ("dictionary", "multimap", "padded"):
        dictionary = name == "dictionary"
        capacity = max(sizes) if name == "padded" else None
        path = directory / name
        if capacity:
            cache = SecureKV.padded_snapshot(
                path, entries, capacity=capacity, record_size=size
            )
        else:
            cache = SecureKV(FolderStore(path), dictionary=dictionary, record_size=size)
            for entry in entries:
                cache.add(*entry)
        for label, prompts in queries.items():
            # Retain setup writes and reset search history between workload runs.
            start = len(cache.store.trace)
            results.setdefault(label, {})[name] = measure(
                cache, root, entries, prompts, dictionary=dictionary, capacity=capacity
            )
            del cache.store.trace[start:]
    return {
        "list_size_histogram": {"1": 24, "4": 6, "16": 1, "32": 2},
        "capacity": max(sizes),
        "real_records": len(entries),
        "workloads": results,
    }


# Compare restored and full prefill on both sides of MLX's 256-token cache allocation step.
def longer_qwen(directory):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from qwen_demo import MLX_LM, MODEL, REVISION, generate, restore, snapshot

    model, tokenizer = load(MODEL, revision=REVISION)
    background = tokenizer.encode(
        " The trail crosses a ridge and winds down through a grove of cedar trees."
        * 64,
        add_special_tokens=False,
    )
    ending = tuple(
        tokenizer.encode(" Write a short story about a", add_special_tokens=False)
    )
    blocks = [
        tuple(tokenizer.encode(text, add_special_tokens=False))
        for text in (" fox", " cat")
    ]
    suffixes = [
        tuple(tokenizer.encode(text, add_special_tokens=False))
        for text in (
            ".",
            (
                " that lives in a forest near a river. Begin when the animal wakes up "
                "and notices that the trail is covered in fresh snow. Story:"
            ),
        )
    ]
    if len(blocks[0]) != len(blocks[1]) or not all(suffixes):
        raise RuntimeError("Expected equal continuation lengths and nonempty suffixes")
    client = directory / "client"
    client.mkdir(mode=0o700)
    path = client / "cache.safetensors"
    results = []
    for length in (32, 128, 256, 512):
        prefix = tuple(background[: length - len(ending) - len(blocks[0])]) + ending
        store = FolderStore(directory / f"storage-{length}")
        cache = SecureKV(store)
        context = Context("followup", f"{MODEL}@{REVISION}/mlx-lm-{MLX_LM}", (prefix,))
        digests = {}
        for block in blocks:
            payload = snapshot(model, prefix + block, path)
            digests[block] = hashlib.sha256(payload).digest()
            cache.add(context, block, payload)
            path.unlink()
        stored = sum(event.size for _, group in store.trace for event in group)
        comparisons = []
        for block in blocks:
            for suffix in suffixes:
                restored = restore(cache, context, block, path)
                with path.open("rb") as file:
                    matches_snapshot = (
                        hashlib.file_digest(file, "sha256").digest() == digests[block]
                    )
                path.unlink()
                if not matches_snapshot:
                    raise RuntimeError(
                        "Restored snapshot bytes differ from the original"
                    )
                if len(prefix + block) != length or any(
                    layer.offset != length for layer in restored
                ):
                    raise RuntimeError("Restored cache has the wrong token count")
                resumed = generate(model, suffix, restored)
                full = generate(model, prefix + block + suffix)
                matches_full = len(resumed) == 10 and resumed == full
                comparison = {
                    "continuation_ids": block,
                    "suffix_ids": suffix,
                    "resumed_ids": resumed,
                    "full_prefill_ids": full,
                    "match": matches_full,
                    "restored_snapshot_bytes_match": matches_snapshot,
                    "encrypted_bytes_fetched": sum(
                        event.size for event in store.trace[-1][1]
                    ),
                }
                if not matches_full:
                    # Separate the effect of split prefill from serialization and storage.
                    live_cache = make_prompt_cache(model)
                    mx.eval(model(mx.array([prefix + block]), cache=live_cache))
                    comparison["in_memory_split_prefill_ids"] = generate(
                        model, suffix, live_cache
                    )
                comparisons.append(comparison)
        results.append(
            {
                "cached_tokens": length,
                "encrypted_bytes_stored": stored,
                "comparisons": comparisons,
            }
        )
    return {"model": MODEL, "revision": REVISION, "mlx_lm": MLX_LM, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("synthetic", "qwen"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(
        dir=Path.cwd(), prefix="securekv-followup-"
    ) as tmp:
        result = (skewed if args.experiment == "synthetic" else longer_qwen)(Path(tmp))
    print(json.dumps(result, indent=2))
    if args.experiment == "qwen" and not all(
        item["match"] for row in result["results"] for item in row["comparisons"]
    ):
        raise SystemExit(1)
