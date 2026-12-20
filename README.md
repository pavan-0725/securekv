# SecureKV

Implementation of the CS 666 proposal *SecureKV: Protecting LLM KV caches with
encrypted multimaps* (`SecureKV_Overleaf.pdf`). It implements Pi_bas from
Cash et al. (NDSS 2014, Fig. 2) unchanged, with the instantiation of Section 4.5.

## Setup

    /opt/homebrew/bin/python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Run

    .venv/bin/python -m pytest -q tests          # correctness and tamper tests
    .venv/bin/python -m experiments.synthetic     # tables R1, R2 (+ response volume)
    .venv/bin/python -m experiments.qwen3_demo    # table R4 (downloads ~350 MB model once)

LaTeX tables are written to `results/` ready to `\input{}` in Overleaf.

## Where each part of the proposal lives

| Proposal | Code |
|---|---|
| 4.1 contexts p_j = (d, mu, b_1..b_j) | `securekv/encoding.py` `enc_context` |
| 4.3, 4.5 Pi_bas Setup/Search, HMAC-SHA-256, AES-256-CTR, 64-byte entries, sorted index | `securekv/pibas.py` |
| 4.2, 4.5 record files, AES-256-GCM, id as associated data, type byte, context hash | `securekv/records.py` |
| 2.1 honest-but-curious server as a local folder, observation log | `securekv/server.py` |
| 4.4 Next, saving new blocks (Setup again with fresh keys) | `securekv/client.py` |
| 5.4 dictionary / multimap / padded configurations | `securekv/client.py` (`mode`) |
| 5.2 Lemma 1; 5.6 modified, misplaced, missing records | `tests/test_securekv.py` |
| 5.6 measurements, eq. (7), R1, R2 | `experiments/synthetic.py` |
| 5.7 Qwen3 steps 1-4, R4 | `experiments/qwen3_demo.py` |

## Choices the proposal left open

- Synthetic workload: B = 16 tokens, h = 3 blocks, each context has 1..k saved
  continuations (k in 1, 2, 4, 8), seed 666. KV payloads are random bytes of the
  size of a real Qwen3-0.6B block (16 x 114,688 bytes).
- Padding capacity: P = longest list and P = 2 x longest list, so P is never
  exceeded (the client raises an error if it is).
- Response volume is reported as the records returned per search, as the server
  logs it (`results/synthetic/volume.tex`).
- Implementation details that do not change Pi_bas: record ids are fresh in
  each snapshot, each DB(p) list is shuffled (it is a set), and record files are
  uploaded in random order so upload order does not reveal grouping
  (Setup leaks only N).
- Qwen3: model revision `173234aa840d113125e9f2271100ddbaf16c9620`; raw token IDs
  (no chat template); continuations truncated to equal token length; greedy
  decoding (MLX-LM default sampler).

## Notes for the report

- MLX-LM's `save_prompt_cache` stores the KV buffer, which grows in steps of 256
  tokens, so a 43-token snapshot is ~29.4 MB (28 layers x K,V x 8 heads x 256 x
  128 x 2 bytes). Snapshot length therefore reveals prefix length only to the
  nearest 256 tokens.
- With the dictionary, a miss returns 0 records; with the multimap, a miss on b
  still returns all of MM[p]. This is why the multimap transfers more even for
  k = 1.
