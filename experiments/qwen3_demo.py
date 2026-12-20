"""Proof of concept with Qwen3 (Section 5.7): table R4.

Stores complete prompt-cache snapshots for p||b1 and p||b2 under the shared
label p, retrieves the whole list, restores the selected snapshot into
Qwen3-0.6B (4-bit, MLX-LM), resumes on an uncached suffix and compares ten
greedy tokens with a run on the same full token sequence without a cache.
Finally modifies the stored snapshots and checks they are rejected before any
cache is loaded into the model.

Usage:  python -m experiments.qwen3_demo
"""

import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

from securekv import Client, Server
from securekv.server import Counters

MODEL = "Qwen/Qwen3-0.6B-MLX-4bit"
N_TOKENS = 10
D = "demo-user"

PREFIX = ("You are a careful assistant for a university course on applied cryptography. "
          "Answer precisely and keep each answer short. The student asks: ")
CONTINUATIONS = [
    "What is the difference between a block cipher and a stream cipher, in simple words?",
    "Why do people say that a message authentication code is not the same as a signature?",
]
SUFFIXES = [" Please give one concrete example.", " Please answer in two sentences."]

CLIENT_DIR = Path("client_private")   # trusted client; plaintext snapshots only here
STORE = Path("server_store/qwen3")    # untrusted server folder
OUT = Path("results/qwen3")


def serialize(cache) -> bytes:
    with tempfile.NamedTemporaryFile(dir=CLIENT_DIR, suffix=".safetensors") as f:
        save_prompt_cache(f.name, cache)
        return Path(f.name).read_bytes()


def deserialize(blob: bytes):
    with tempfile.NamedTemporaryFile(dir=CLIENT_DIR, suffix=".safetensors") as f:
        f.write(blob)
        f.flush()
        return load_prompt_cache(f.name)


def greedy(model, tokens, cache=None):
    out = []
    for tok, _ in generate_step(mx.array(tokens), model, max_tokens=N_TOKENS,
                                prompt_cache=cache):
        out.append(int(tok))
    return out


def main():
    CLIENT_DIR.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = load(MODEL)
    mu = f"{MODEL}|mlx-lm={version('mlx-lm')}|mlx={version('mlx')}|kv=unquantized"

    p = tok.encode(PREFIX)
    conts = [tok.encode(c) for c in CONTINUATIONS]
    L = min(len(c) for c in conts)
    conts = [c[:L] for c in conts]   # continuations of equal token length
    sufs = [tok.encode(s) for s in SUFFIXES]
    assert all(len(s) > 0 for s in sufs)

    # Step 1: prefill p||b_i, save and serialize each prompt cache, store under label p.
    client = Client(Server(STORE), mode="multimap")
    sizes = []
    for b in conts:
        cache = make_prompt_cache(model)
        model(mx.array(p + b)[None], cache=cache)
        mx.eval([c.state for c in cache])
        snap = serialize(cache)
        sizes.append(len(snap))
        client.add(D, mu, p, b, snap)
    client.publish()
    bytes_stored = client.server.bytes_stored()

    rows = []
    for i, (b, s) in enumerate(zip(conts, sufs), start=1):
        # Step 2: search p, fetch and authenticate the whole list, pick b_i, load it.
        client.server.counters = Counters()
        snap = client.next(D, mu, p, b)
        assert snap is not None, "cache miss"
        fetched = client.server.counters.bytes_transferred
        volume = client.server.search_volumes()[-1]
        cache = deserialize(snap)

        # Step 3: feed only the uncached suffix; compare with a run without cache.
        with_cache = greedy(model, s, cache)
        without = greedy(model, p + b + s)
        matches = sum(x == y for x, y in zip(with_cache, without))
        rows.append(dict(
            continuation=f"b{i}", tokens_reused=len(p) + len(b), suffix_tokens=len(s),
            matching=matches, generated_cached=with_cache, generated_full=without,
            text_cached=tok.decode(with_cache), text_full=tok.decode(without),
            snapshot_bytes=sizes[i - 1], bytes_stored=bytes_stored,
            bytes_fetched=fetched, response_volume=volume,
        ))
        print(f"b{i}: reused {len(p) + len(b)} tokens, {matches}/{N_TOKENS} tokens match, "
              f"fetched {fetched:,} B; cached: {tok.decode(with_cache)!r}")

    # Step 4: modify the stored snapshots; the client must reject them before loading.
    files = sorted((STORE / "records").iterdir())
    originals = {f: f.read_bytes() for f in files}
    for f, data in originals.items():
        data = bytearray(data)
        data[len(data) // 2] ^= 1
        f.write_bytes(bytes(data))
    for row, b in zip(rows, conts):
        before = client.stats.rejected
        snap = client.next(D, mu, p, b)
        row["tamper_rejected"] = snap is None and client.stats.rejected > before
        # snap is None, so deserialize()/load_prompt_cache is never reached.
    for f, data in originals.items():
        f.write_bytes(data)

    meta = dict(model=MODEL, mlx_lm=version("mlx-lm"), mlx=version("mlx"),
                prefix_tokens=len(p), block_tokens=L,
                kv_bytes_per_token=[sz / (len(p) + L) for sz in sizes])
    (OUT / "qwen3.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2))

    def mb(n):
        return f"{n / 2**20:.1f} MB"
    tex = [r"\begin{tabular}{lrrrrl}", r"\toprule",
           r"Continuation & Tokens reused & Matching tokens (of 10) & Bytes stored & Bytes fetched & Tamper rejected \\",
           r"\midrule"]
    for r in rows:
        tex.append(f"${r['continuation'][0]}_{r['continuation'][1]}$ & {r['tokens_reused']} & "
                   f"{r['matching']} & {mb(r['bytes_stored'])} & {mb(r['bytes_fetched'])} & "
                   f"{'Yes' if r['tamper_rejected'] else 'No'} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "R4.tex").write_text("\n".join(tex) + "\n")
    print("tamper rejected:", [r["tamper_rejected"] for r in rows])
    print(json.dumps(meta, indent=2))
    print(f"wrote {OUT}/R4.tex and qwen3.json")


if __name__ == "__main__":
    main()
