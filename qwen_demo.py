"""Check that Qwen3 can resume inference from an authenticated cache."""

import json
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

from securekv import Context, FolderStore, IntegrityError, SecureKV

MODEL = "Qwen/Qwen3-0.6B-MLX-4bit"
REVISION = "173234aa840d113125e9f2271100ddbaf16c9620"
MLX_LM = "0.32.2"


# Prefill only the cached tokens, then serialize the resulting attention state.
def snapshot(model, tokens, path):
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([tokens]), cache=cache))
    save_prompt_cache(str(path), cache)
    return path.read_bytes()


# Check the whole encrypted list before passing any bytes to MLX-LM.
def restore(cache, context, block, path):
    payload = cache.next(context, block)
    if payload is None:
        raise RuntimeError("Expected Qwen3 snapshot is missing")
    path.write_bytes(payload)
    return load_prompt_cache(str(path))


# Compare exactly ten greedy token IDs, with no early stop on special tokens.
def generate(model, tokens, cache=None):
    return [
        int(token)
        for token, _ in generate_step(
            mx.array(tokens), model, max_tokens=10, prompt_cache=cache
        )
    ]


# Run the two continuations under one label and report the actual ciphertext costs.
def run(directory):
    model, tokenizer = load(MODEL, revision=REVISION)
    prefix = tuple(
        tokenizer.encode("Write a short story about a", add_special_tokens=False)
    )
    blocks = [
        tuple(tokenizer.encode(text, add_special_tokens=False))
        for text in (" fox", " cat")
    ]
    suffix = tuple(tokenizer.encode(" in a forest. Story:", add_special_tokens=False))
    if not prefix or not suffix or not blocks[0] or blocks[0] == blocks[1]:
        raise RuntimeError("The prompts do not form two distinct continuations")
    if len(blocks[0]) != len(blocks[1]):
        raise RuntimeError("Continuation lengths differ")

    client = directory / "client"
    client.mkdir(mode=0o700)
    path = client / "cache.safetensors"
    store = FolderStore(directory / "storage")
    cache = SecureKV(store)
    context = Context("demo", f"{MODEL}@{REVISION}/mlx-lm-{MLX_LM}", (prefix,))
    for block in blocks:
        cache.add(context, block, snapshot(model, prefix + block, path))
        path.unlink()

    writes = [event for _, group in store.trace for event in group]
    results = []
    for block in blocks:
        restored = restore(cache, context, block, path)
        path.unlink()
        reused = len(prefix) + len(block)
        if any(layer.offset != reused for layer in restored):
            raise RuntimeError("Restored cache has the wrong token count")
        resumed = generate(model, suffix, restored)
        full = generate(model, prefix + block + suffix)
        results.append(
            {
                "continuation_ids": block,
                "cached_tokens_reused": reused,
                "encrypted_bytes_fetched": sum(
                    event.size for event in store.trace[-1][1]
                ),
                "resumed_ids": resumed,
                "full_prefill_ids": full,
                "match": len(resumed) == 10 and resumed == full,
            }
        )

    encrypted_path = store.path / writes[0].address.hex()
    blob = encrypted_path.read_bytes()
    encrypted_path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    rejected = False
    try:
        restore(cache, context, blocks[0], path)
    except IntegrityError:
        rejected = not path.exists()
    return {
        "model": MODEL,
        "revision": REVISION,
        "mlx_lm": MLX_LM,
        "prefix_ids": prefix,
        "suffix_ids": suffix,
        "encrypted_bytes_stored": sum(event.size for event in writes),
        "continuations": results,
        "tamper_rejected_before_load": rejected,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(
        dir=Path.cwd(), prefix="securekv-qwen-"
    ) as directory:
        result = run(Path(directory))
    print(json.dumps(result, indent=2))
    if not result["tamper_rejected_before_load"] or not all(
        item["match"] for item in result["continuations"]
    ):
        raise SystemExit(1)
