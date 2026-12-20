"""Synthetic block-level experiments (Sections 5.4-5.6): tables R1 and R2.

Workload: a prefix tree of complete prompt blocks of B tokens, h blocks deep.
Every context has between 1 and k saved next blocks (seeded), so list sizes
vary and padding has something to hide. All three configurations store the
same logical records; only the grouping and padding change.

KV payloads are random bytes of the size a real Qwen3-0.6B block would have
(B tokens x KV bytes per token), so byte counts are realistic.

Usage:  python -m experiments.synthetic [--ks 1 2 4 8] [--queries 24]
"""

import argparse
import json
import os
import random
import shutil
import statistics
import time
from pathlib import Path

from securekv import Client, Server

D = "user0"
MU = "Qwen3-0.6B-MLX-4bit|B={B}|kv=bf16"
# Qwen3-0.6B: 28 layers x (K and V) x 8 KV heads x head dim 128 x 2 bytes.
QWEN3_KV_BYTES_PER_TOKEN = 28 * 2 * 8 * 128 * 2  # 114,688


def build_tree(k, h, B, rng, vocab=151_000):
    """Return {prefix tuple: [block tuples]} for a tree of depth h."""
    tree, frontier = {}, [()]
    for _ in range(h):
        nxt = []
        for prefix in frontier:
            n = rng.randint(1, k)
            blocks = [tuple(rng.randrange(vocab) for _ in range(B)) for _ in range(n)]
            tree[prefix] = blocks
            nxt += [prefix + b for b in blocks]
        frontier = nxt
    return tree, frontier  # frontier = full cached prompts (leaves)


def run_config(mode, P, tree, payloads, queries, B, h, mu, root):
    server = Server(root / f"{mode}_{P or 0}")
    client = Client(server, mode=mode, P=P)
    for prefix, blocks in tree.items():
        for b in blocks:
            client.add(D, mu, prefix, b, payloads[prefix + b])
    t0 = time.perf_counter()
    client.publish()
    setup_s = time.perf_counter() - t0
    stored = server.bytes_stored()
    uploaded = server.counters.bytes_uploaded
    server.counters.bytes_uploaded = 0

    requested = hits = correct = misses = 0
    formula_ok = True
    t0 = time.perf_counter()
    for tokens, expect_hits in queries:
        before = server.counters.records_fetched
        states = client.lookup(D, mu, tokens, B)
        n_blocks = len(tokens) // B
        requested += min(len(states) + 1, n_blocks)  # blocks actually looked up
        hits += len(states)
        misses += 1 if len(states) < n_blocks else 0
        for j, kv in enumerate(states):
            correct += kv == payloads[tuple(tokens[:(j + 1) * B])]
        if expect_hits == h:  # eq. (7): records returned for a fully cached prompt
            got = server.counters.records_fetched - before
            if mode == "dictionary":
                want = h
            elif mode == "multimap":
                want = sum(len(tree[tuple(tokens[:j * B])]) for j in range(h))
            else:
                want = h * P
            formula_ok &= got == want
    query_s = time.perf_counter() - t0

    vols = server.search_volumes()
    result = dict(
        mode=mode, P=P, records=sum(1 for _ in (server.root / "records").iterdir()),
        bytes_stored=stored, bytes_uploaded=uploaded,
        bytes_transferred=server.counters.bytes_transferred,
        records_fetched=server.counters.records_fetched,
        blocks_requested=requested, hits=hits, correct=correct, misses=misses,
        hit_rate=hits / requested,
        volume_min=min(vols), volume_max=max(vols),
        volume_mean=statistics.mean(vols), volume_distinct=sorted(set(vols)),
        formula_eq7_ok=formula_ok, setup_s=setup_s, query_s=query_s,
        rejected=client.stats.rejected, missing=client.stats.missing,
    )
    shutil.rmtree(server.root)
    return result


def tamper_checks(root, B, mu):
    """Section 5.6: modified, misplaced and missing records."""
    out = {}
    rng = random.Random(0)
    blocks = [tuple(rng.randrange(1000) for _ in range(B)) for _ in range(3)]

    def fresh(name):
        c = Client(Server(root / name), mode="multimap")
        c.add(D, mu, (), blocks[0], os.urandom(1024))
        c.add(D, mu, (), blocks[1], os.urandom(1024))
        c.add(D, mu, (), blocks[2], os.urandom(1024))
        c.publish()
        return c, sorted((c.server.root / "records").iterdir())

    c, files = fresh("modified")
    for f in files:
        data = bytearray(f.read_bytes()); data[len(data) // 2] ^= 1; f.write_bytes(bytes(data))
    out["modified"] = dict(served=c.next(D, mu, (), blocks[0]) is not None,
                           rejected=c.stats.rejected)

    c, files = fresh("misplaced")
    a, b = files[0].read_bytes(), files[1].read_bytes()
    files[0].write_bytes(b); files[1].write_bytes(a)
    c.next(D, mu, (), blocks[0])
    out["misplaced"] = dict(rejected=c.stats.rejected)

    c, files = fresh("missing")
    for f in files:
        f.unlink()
    out["missing"] = dict(served=c.next(D, mu, (), blocks[0]) is not None,
                          missing=c.stats.missing)
    for name in ("modified", "misplaced", "missing"):
        shutil.rmtree(root / name)
    return out


def fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def label(r):
    return {"dictionary": "Encrypted dictionary", "multimap": "Encrypted multimap",
            "padded": f"Padded, $P = {r['P']}$"}[r["mode"]]


def write_tables(all_results, out):
    r1 = [r"\begin{tabular}{rlrrr}", r"\toprule",
          r"$k$ & Configuration & Cache hit rate & Correct states recovered & Cache misses \\",
          r"\midrule"]
    r2 = [r"\begin{tabular}{rlrrrr}", r"\toprule",
          r"$k$ & Configuration & Bytes stored & Ratio to dictionary & Bytes transferred & Ratio to dictionary \\",
          r"\midrule"]
    vol = [r"\begin{tabular}{rlrrrl}", r"\toprule",
           r"$k$ & Configuration & Min & Mean & Max & Distinct volumes \\", r"\midrule"]
    md = ["| k | Configuration | Hit rate | Correct/hits | Misses | Stored | ×dict | Transferred | ×dict | Volumes seen |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, results in all_results.items():
        base = results[0]
        for r in results:
            name = label(r)
            r1.append(f"{k} & {name} & {r['hit_rate']:.3f} & {r['correct']}/{r['hits']} & {r['misses']} \\\\")
            r2.append(f"{k} & {name} & {fmt_bytes(r['bytes_stored'])} & "
                      f"{r['bytes_stored'] / base['bytes_stored']:.2f} & "
                      f"{fmt_bytes(r['bytes_transferred'])} & "
                      f"{r['bytes_transferred'] / base['bytes_transferred']:.2f} \\\\")
            distinct = r["volume_distinct"]
            ds = ", ".join(map(str, distinct)) if len(distinct) <= 6 else f"{len(distinct)} values"
            vol.append(f"{k} & {name} & {r['volume_min']} & {r['volume_mean']:.2f} & {r['volume_max']} & {ds} \\\\")
            md.append(f"| {k} | {name.replace('$', '')} | {r['hit_rate']:.3f} | {r['correct']}/{r['hits']} | "
                      f"{r['misses']} | {fmt_bytes(r['bytes_stored'])} | {r['bytes_stored'] / base['bytes_stored']:.2f} | "
                      f"{fmt_bytes(r['bytes_transferred'])} | {r['bytes_transferred'] / base['bytes_transferred']:.2f} | {ds} |")
        for t in (r1, r2, vol):
            t.append(r"\midrule")
    for t in (r1, r2, vol):
        t[-1] = r"\bottomrule"
        t.append(r"\end{tabular}")
    (out / "R1.tex").write_text("\n".join(r1) + "\n")
    (out / "R2.tex").write_text("\n".join(r2) + "\n")
    (out / "volume.tex").write_text("\n".join(vol) + "\n")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8],
                    help="maximum saved continuations per context")
    ap.add_argument("--h", type=int, default=3, help="blocks per cached prompt")
    ap.add_argument("--B", type=int, default=16, help="tokens per block")
    ap.add_argument("--kv-bytes-per-token", type=int, default=QWEN3_KV_BYTES_PER_TOKEN)
    ap.add_argument("--queries", type=int, default=24,
                    help="cached prompts sampled per k (each also queried with a changed last block)")
    ap.add_argument("--seed", type=int, default=666)
    ap.add_argument("--out", type=Path, default=Path("results/synthetic"))
    ap.add_argument("--store", type=Path, default=Path("server_store"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    mu = MU.format(B=args.B)
    kv_len = args.B * args.kv_bytes_per_token
    all_results = {}

    for k in args.ks:
        rng = random.Random(args.seed + k)
        tree, leaves = build_tree(k, args.h, args.B, rng)
        payloads = {prefix + b: rng.randbytes(kv_len)
                    for prefix, blocks in tree.items() for b in blocks}
        sample = rng.sample(leaves, min(args.queries, len(leaves)))
        queries = []
        for leaf in sample:
            queries.append((list(leaf), args.h))                       # fully cached
            changed = list(leaf[:-args.B]) + [rng.randrange(151_000) for _ in range(args.B)]
            queries.append((changed, args.h - 1))                      # last block uncached
        longest = max(len(v) for v in tree.values())
        configs = [("dictionary", None), ("multimap", None),
                   ("padded", longest), ("padded", 2 * longest)]
        results = []
        for mode, P in configs:
            r = run_config(mode, P, tree, payloads, queries, args.B, args.h, mu, args.store)
            results.append(r)
            print(f"k={k} {mode:10s} P={P or '-':>3} records={r['records']:4d} "
                  f"stored={fmt_bytes(r['bytes_stored']):>9s} transferred={fmt_bytes(r['bytes_transferred']):>9s} "
                  f"hit={r['hit_rate']:.3f} correct={r['correct']}/{r['hits']} eq7={r['formula_eq7_ok']}")
        all_results[k] = results

    tamper = tamper_checks(args.store, args.B, mu)
    print("tamper:", tamper)
    md = write_tables(all_results, args.out)
    params = {k: v for k, v in vars(args).items() if k not in ("out", "store")}
    (args.out / "results.json").write_text(json.dumps(
        dict(params=params, kv_bytes_per_block=kv_len, results=all_results, tamper=tamper),
        indent=2, default=str))
    (args.out / "summary.md").write_text(
        f"# Synthetic results\n\nParameters: {params}\n\n{md}\n\nTamper checks: {tamper}\n")
    print(f"\nwrote {args.out}/R1.tex, R2.tex, volume.tex, results.json, summary.md")


if __name__ == "__main__":
    main()
