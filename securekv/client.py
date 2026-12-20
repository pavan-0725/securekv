"""The trusted client (Sections 2.1, 4.4 and 4.5).

The client keeps the keys and the logical cache, a mapping from the context
p = (d, mu, b_1..b_j) to the list of saved (b, v) pairs (eq. 3). To make blocks
available it runs Setup on a snapshot of the whole logical cache with fresh
keys (Section 4.4, "Saving new blocks").

Three configurations (Section 5.4), all built from the same logical records:
  "multimap"   : label p, every saved continuation under it            (Pi_bas)
  "padded"     : as multimap, each nonempty list padded to exactly P    (naive padding)
  "dictionary" : label p || b, one record per label                     (Pi_bas, full prefix)
"""

import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import pibas, records
from .encoding import enc_context
from .server import Server

MODES = ("dictionary", "multimap", "padded")

Context = Tuple[str, str, Tuple[int, ...]]  # (d, mu, preceding tokens)


@dataclass
class ClientStats:
    rejected: int = 0   # failed authentication or context check
    missing: int = 0    # identifier returned by Search but file not served
    dummies: int = 0    # dummy records discarded after decryption


@dataclass
class Client:
    server: Server
    mode: str = "multimap"
    P: Optional[int] = None
    logical: Dict[Context, List[Tuple[Tuple[int, ...], bytes]]] = field(
        default_factory=lambda: defaultdict(list))
    stats: ClientStats = field(default_factory=ClientStats)
    _K: Optional[bytes] = None
    _KE: Optional[bytes] = None

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode == "padded" and not self.P:
            raise ValueError("padded mode needs a padding capacity P")

    # ---- private logical cache ----
    def add(self, d: str, mu: str, prefix: Sequence[int], block: Sequence[int],
            kv: bytes):
        """Add (b, v(p, b)) to MM[p] in the private logical cache."""
        ctx = (d, mu, tuple(prefix))
        b = tuple(block)
        if any(existing == b for existing, _ in self.logical[ctx]):
            return
        self.logical[ctx].append((b, kv))

    # ---- Setup: build and upload a new encrypted snapshot ----
    def publish(self):
        K = os.urandom(32)    # master key K, fresh for each snapshot
        KE = os.urandom(32)   # record key K_E, fresh for each snapshot
        DB: Dict[bytes, List[bytes]] = {}
        files: List[Tuple[bytes, bytes]] = []

        for (d, mu, prefix), entries in self.logical.items():
            if not entries:
                continue
            p = enc_context(d, mu, prefix)
            if self.mode == "dictionary":
                for block, kv in entries:
                    rid = os.urandom(pibas.ID_LEN)
                    files.append((rid, records.seal(KE, rid, p, block, kv)))
                    DB[enc_context(d, mu, prefix + block)] = [rid]
                continue

            ids = []
            for block, kv in entries:
                rid = os.urandom(pibas.ID_LEN)
                files.append((rid, records.seal(KE, rid, p, block, kv)))
                ids.append(rid)
            if self.mode == "padded":
                if len(ids) > self.P:
                    raise ValueError(
                        f"list of size {len(ids)} exceeds padding capacity P={self.P}")
                block_len = max(len(b) for b, _ in entries)
                kv_len = max(len(v) for _, v in entries)
                for _ in range(self.P - len(ids)):
                    rid = os.urandom(pibas.ID_LEN)
                    files.append((rid, records.dummy(KE, rid, p, block_len, kv_len)))
                    ids.append(rid)
            random.SystemRandom().shuffle(ids)  # DB(p) is a set; order carries nothing
            DB[p] = ids

        self.server.reset()
        # Upload record files in random order so the upload order does not
        # reveal which records share a list (Setup leaks only N).
        random.SystemRandom().shuffle(files)
        for rid, blob in files:
            self.server.put_record(rid, blob)
        self.server.put_index(pibas.setup(K, DB))
        self._K, self._KE = K, KE

    # ---- Next (Section 4.4) ----
    def next(self, d: str, mu: str, prefix: Sequence[int],
             block: Sequence[int]) -> Optional[bytes]:
        """Return v(p, b) if (b, v(p, b)) is in MM[p], otherwise None (bottom)."""
        prefix, block = tuple(prefix), tuple(block)
        p = enc_context(d, mu, prefix)
        searched = p if self.mode != "dictionary" else enc_context(d, mu, prefix + block)

        K1, K2 = pibas.token(self._K, searched)
        ids = self.server.search(K1, K2)

        found = None
        for rid in ids:  # fetch and decrypt every record in the list
            blob = self.server.get_record(rid)
            if blob is None:
                self.stats.missing += 1
                continue
            opened = records.open_record(self._KE, rid, blob, p)
            if opened is None:
                self.stats.rejected += 1
                continue
            kind, b, kv = opened
            if kind == records.DUMMY:
                self.stats.dummies += 1
                continue
            if tuple(b) == block:
                found = kv
        return found

    def lookup(self, d: str, mu: str, tokens: Sequence[int], B: int) -> List[bytes]:
        """Reuse consecutive cached blocks of a prompt (Lemma 1).

        Calls Next for each complete block in order and stops at the first miss;
        the caller computes the remaining blocks without further cache reuse.
        """
        states = []
        for j in range(len(tokens) // B):
            kv = self.next(d, mu, tokens[:j * B], tokens[j * B:(j + 1) * B])
            if kv is None:
                break
            states.append(kv)
        return states
