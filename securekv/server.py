"""The untrusted storage server, represented by a local folder (Section 2.1).

The folder holds index.bin and records/<hex(id)>.bin. The server is
honest-but-curious: it answers requests correctly and records everything it
can observe, which is the log the leakage discussion in Section 5.1 refers to.
Byte counters measure the storage and data transfer reported in Section 5.6.
"""

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import pibas


@dataclass
class Counters:
    bytes_uploaded: int = 0     # client -> server during Setup
    bytes_up: int = 0           # client -> server during retrieval
    bytes_down: int = 0         # server -> client during retrieval
    searches: int = 0
    records_fetched: int = 0

    @property
    def bytes_transferred(self) -> int:
        return self.bytes_up + self.bytes_down


@dataclass
class Server:
    root: Path
    counters: Counters = field(default_factory=Counters)
    log: List[tuple] = field(default_factory=list)  # what the server observes
    _index: Optional[Dict[bytes, bytes]] = None

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- upload of a snapshot ----
    def reset(self):
        """Discard the previous snapshot before a new Setup."""
        for name in ("index.bin", "records"):
            path = self.root / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        (self.root / "records").mkdir()
        self._index = None
        self.counters = Counters()
        self.log = []

    def put_index(self, gamma: bytes):
        (self.root / "index.bin").write_bytes(gamma)
        self.counters.bytes_uploaded += len(gamma)
        self.log.append(("setup", len(gamma) // pibas.ENTRY_LEN))  # leaks N

    def put_record(self, rid: bytes, blob: bytes):
        (self.root / "records" / f"{rid.hex()}.bin").write_bytes(blob)
        self.counters.bytes_uploaded += len(blob)
        self.log.append(("put", rid.hex(), len(blob)))

    # ---- retrieval ----
    def search(self, K1: bytes, K2: bytes) -> List[bytes]:
        if self._index is None:
            self._index = pibas.load_index((self.root / "index.bin").read_bytes())
        ids = pibas.search(self._index, K1, K2)
        self.counters.searches += 1
        self.counters.bytes_up += len(K1) + len(K2)
        self.counters.bytes_down += len(ids) * pibas.ID_LEN
        # Search pattern (K1 repeats iff the context repeats) and DB(p).
        self.log.append(("search", K1.hex(), [i.hex() for i in ids]))
        return ids

    def get_record(self, rid: bytes) -> Optional[bytes]:
        path = self.root / "records" / f"{rid.hex()}.bin"
        self.counters.bytes_up += len(rid)
        if not path.exists():
            self.log.append(("get", rid.hex(), None))
            return None
        blob = path.read_bytes()
        self.counters.records_fetched += 1
        self.counters.bytes_down += len(blob)
        self.log.append(("get", rid.hex(), len(blob)))
        return blob

    # ---- measurement ----
    def bytes_stored(self) -> int:
        total = 0
        for dirpath, _, files in os.walk(self.root):
            for f in files:
                total += os.path.getsize(os.path.join(dirpath, f))
        return total

    def search_volumes(self) -> List[int]:
        """Response volume of each search, as the server sees it."""
        return [len(e[2]) for e in self.log if e[0] == "search"]
