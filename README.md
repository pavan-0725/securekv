# SecureKV

COMPSCI 666 (Fall 2026) project.

SecureKV stores encrypted prompt-cache records in a local folder. The client keeps the keys and the index in memory. The multimap groups cached continuations under their preceding prompt prefix. A lookup downloads and authenticates the full group before the client selects a continuation.

## Run the prototype

Use Python 3.11 or later. The commands below use Python 3.13, which was used for the recorded runs.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python experiments.py
```

Run the model demo on Apple Silicon. The first run downloads the pinned Qwen3 model revision from Hugging Face.

```sh
.venv/bin/python -m pip install -r requirements-model.txt
HF_HOME="$PWD/.model-cache" .venv/bin/python qwen_demo.py
```

Each script creates temporary storage in the working directory and cleans it up when it finishes. The model download stays in `.model-cache`.

## Use the multimap

```python
from pathlib import Path
from securekv import Context, FolderStore, SecureKV

cache = SecureKV(FolderStore(Path("encrypted-cache")))
root = Context("example-user", "example-model-and-cache-format")
first = (10, 20, 30, 40)
second = (50, 60, 70, 80)

cache.add(root, first, b"first block state")
cache.add(root.after(first), second, b"second block state")

states = cache.recover(root, (first, second))
assert states == [b"first block state", b"second block state"]
```

Give each run a new folder. Use one client and make calls sequentially. Use the same block boundaries for writes and reads, and include settings that affect cache compatibility in the model identifier. `recover` returns the consecutive cached states in prompt order. The caller computes any remaining blocks.

A duplicate add keeps the original value. `search` raises `MissingRecord` when storage omits an expected file. `next` treats that incomplete search as a cache miss. Both methods raise `IntegrityError` for invalid ciphertext or record contents.

## Deliverables

- [Security proof](SECURITY.md) gives the leakage function, confidentiality reduction, and correctness and integrity arguments.
- [Experiment results](RESULTS.md) reports the synthetic comparison and Qwen3 cache restoration. The scripts emit JSON with the byte counts, hit rates, and generated token IDs.

## Reproduce the December results

Use the project root and install the model requirements above on Apple Silicon. The offline setting assumes the pinned model has already been cached. Remove it for the first download.

```sh
.venv/bin/python -m pip install -r requirements-figures.txt
export HF_HOME="$PWD/.model-cache" HF_HUB_OFFLINE=1
.venv/bin/python experiments.py > synthetic_results.json
.venv/bin/python followup_experiments.py synthetic > synthetic_followup_results.json
.venv/bin/python qwen_demo.py > qwen_results.json
.venv/bin/python followup_experiments.py qwen > qwen_followup_results.json
.venv/bin/python figures.py
```

The longer Qwen3 comparison writes its JSON before returning status 1 on any token divergence. Inspect the mismatching IDs and in-memory control and run the figure command separately if the shell stops. The [December results](RESULTS.md) include captions for the [figures and CSV](output/december/). The older report PDF has the previous byte counts.

A missing or invalid slot can be replaced by calling `add` with the recomputed state after the failure is detected. The client retires the old address. Padded snapshots remain read-only.
