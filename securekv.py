"""Encrypted cache records and the folder-backed storage interface."""

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_BYTES = 12
OVERHEAD = NONCE_BYTES + 16
MAX_WRITES = 2**32
MAX_PLAINTEXT = 2**31 - 1


class IntegrityError(ValueError):
    """A stored record failed authentication or disagreed with the client index."""


class MissingRecord(IntegrityError):
    """Storage omitted a record that the client expected."""


# Prefix each field with its length so different tuples cannot encode alike.
def encode(*fields: bytes) -> bytes:
    return b"".join(len(field).to_bytes(4, "big") + field for field in fields)


# Give each token a fixed width so boundaries remain unambiguous.
def token_bytes(tokens: tuple[int, ...]) -> bytes:
    return b"".join(token.to_bytes(4, "big") for token in tokens)


@dataclass(frozen=True)
class Context:
    domain: str
    model: str
    blocks: tuple[tuple[int, ...], ...] = ()

    # Include the domain, model and all preceding blocks to isolate cache reuse.
    def encoded(self) -> bytes:
        return encode(
            self.domain.encode(), self.model.encode(), *map(token_bytes, self.blocks)
        )

    # Extend the full prefix after a hit so the next lookup uses the right context.
    def after(self, block: tuple[int, ...]) -> "Context":
        return Context(self.domain, self.model, (*self.blocks, block))


# Put a type byte inside the encryption so real and dummy slots look alike.
def record(context: Context, block: tuple[int, ...], value: bytes) -> bytes:
    return b"\x01" + encode(
        hashlib.sha256(context.encoded()).digest(), token_bytes(block), value
    )


@dataclass(frozen=True)
class Event:
    action: str
    address: bytes
    size: int


class FolderStore:
    # Require a fresh folder so a new run never adopts a previous run's files.
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir()
        self.trace: list[tuple[str, tuple[Event, ...]]] = []

    # Use only the opaque address to name a file and refuse to overwrite it.
    def write(self, address: bytes, blob: bytes) -> None:
        with (self.path / address.hex()).open("xb") as file:
            file.write(blob)
        self.trace.append(("add", (Event("write", address, len(blob)),)))

    # Fetch the whole group before the client checks or selects any record.
    def read(self, addresses: list[bytes]) -> list[bytes | None]:
        records = []
        events = []
        for address in addresses:
            try:
                blob = (self.path / address.hex()).read_bytes()
            except FileNotFoundError:
                blob = None
            records.append(blob)
            events.append(Event("read", address, 0 if blob is None else len(blob)))
        self.trace.append(("search", tuple(events)))
        return records


class SecureKV:
    # Generate separate keys and keep all slot identities in client memory.
    def __init__(self, store: FolderStore, *, dictionary=False, record_size=None):
        if record_size is not None and not 1 <= record_size <= MAX_PLAINTEXT:
            raise ValueError("Invalid plaintext record size")
        self.store = store
        self._naming_key = secrets.token_bytes(32)
        self._cipher = AESGCM(secrets.token_bytes(32))
        self._counter = 0
        self._addresses: set[bytes] = set()
        self._index: dict[Context, list[tuple[int, ...] | None]] = {}
        self._failed = set()
        self._retired = set()
        self._dictionary = dictionary
        self._record_size = record_size
        self._sealed = False
        self._aborted = False

    # Group records by preceding context or by full prefix for exact lookup.
    def _label(self, context, block):
        return context.after(block) if self._dictionary else context

    # Name each slot deterministically while keeping its context private.
    def _address(self, label, slot):
        return hmac.digest(
            self._naming_key, label.encoded() + slot.to_bytes(8, "big"), "sha256"
        )

    # Stop after a collision or failed write so a partial run cannot resume.
    def _check_active(self):
        if self._aborted:
            raise RuntimeError("The cache run has aborted")

    # Bind the encrypted record to its address and consume each nonce once.
    def _write(self, address, plaintext):
        self._check_active()
        if self._sealed:
            raise RuntimeError("This snapshot is read-only")
        if address in self._addresses:
            self._aborted = True
            raise RuntimeError("Storage address collision")
        size = len(plaintext) if self._record_size is None else self._record_size
        if not len(plaintext) <= size <= MAX_PLAINTEXT:
            raise ValueError("Record exceeds the plaintext size limit")
        if self._counter >= MAX_WRITES:
            raise RuntimeError("AES-GCM write limit reached")
        nonce = self._counter.to_bytes(NONCE_BYTES, "big")
        self._counter += 1
        blob = nonce + self._cipher.encrypt(
            nonce, plaintext.ljust(size, b"\x00"), address
        )
        try:
            self.store.write(address, blob)
        except OSError:
            self._aborted = True
            raise
        self._addresses.add(address)

    # Keep the first value for each block and record an empty group on duplicates.
    def add(self, context: Context, block: tuple[int, ...], value: bytes) -> bool:
        self._check_active()
        if self._sealed:
            raise RuntimeError("This snapshot is read-only")
        label = self._label(context, block)
        slots = self._index.setdefault(label, [])
        previous = None
        if block in slots:
            previous = self._address(label, slots.index(block))
            if previous not in self._failed:
                self.store.trace.append(("add", ()))
                return False
        self._write(self._address(label, len(slots)), record(context, block, value))
        if previous is not None:
            self._retired.add(previous)
            slots[slots.index(block)] = None
        slots.append(block)
        return True

    @classmethod
    def padded_snapshot(cls, path: Path, entries, *, capacity: int, record_size: int):
        lists = {}
        for context, block, value in entries:
            lists.setdefault(context, {}).setdefault(block, value)
        if capacity < 1 or any(len(blocks) > capacity for blocks in lists.values()):
            raise ValueError("Padding capacity is smaller than a list")
        if any(
            len(record(context, block, value)) > record_size
            for context, blocks in lists.items()
            for block, value in blocks.items()
        ):
            raise ValueError("Snapshot record exceeds the plaintext size limit")
        cache = cls(FolderStore(path), record_size=record_size)
        pending = []
        for context, blocks in lists.items():
            slots = list(blocks) + [None] * (capacity - len(blocks))
            cache._index[context] = slots
            for i, block in enumerate(slots):
                data = (
                    b"\x00" if block is None else record(context, block, blocks[block])
                )
                pending.append((cache._address(context, i), data))
        # Visible counter nonces must follow upload order, never list order.
        for address, data in sorted(pending):
            cache._write(address, data)
        cache._sealed = True
        return cache

    # Authenticate each blob and use the private slot identity to check its contents.
    def _decrypt(self, context, block, address, blob):
        if len(blob) < OVERHEAD:
            raise IntegrityError("Truncated record")
        if self._record_size is not None and len(blob) != self._record_size + OVERHEAD:
            raise IntegrityError("Wrong record size")
        try:
            plaintext = self._cipher.decrypt(
                blob[:NONCE_BYTES], blob[NONCE_BYTES:], address
            )
        except InvalidTag as exc:
            raise IntegrityError("Record failed authentication") from exc
        if block is None:
            if not plaintext or any(plaintext):
                raise IntegrityError("Invalid dummy record")
            return None
        identity = b"\x01" + encode(
            hashlib.sha256(context.encoded()).digest(), token_bytes(block)
        )
        start = len(identity) + 4
        if len(plaintext) < start or not plaintext.startswith(identity):
            raise IntegrityError("Record identity disagrees with the client index")
        end = start + int.from_bytes(plaintext[start - 4 : start], "big")
        if end > len(plaintext) or (
            self._record_size is None and end != len(plaintext)
        ):
            raise IntegrityError("Invalid value length")
        if any(plaintext[end:]):
            raise IntegrityError("Invalid padding")
        return plaintext[start:end]

    # Validate all returned slots before handing any data back to the client.
    def _read(self, label, context):
        self._check_active()
        slots = self._index.get(label, ())
        addresses = [self._address(label, slot) for slot in range(len(slots))]
        active = [
            (b, a)
            for b, a in zip(slots, addresses, strict=True)
            if a not in self._retired
        ]
        blobs = self.store.read([a for _, a in active])
        if len(blobs) != len(active):
            raise IntegrityError("Wrong number of records returned")
        result = {}
        failure = None
        for (block, address), blob in zip(active, blobs, strict=True):
            if blob is None:
                self._failed.add(address)
                continue
            try:
                value = self._decrypt(context, block, address, blob)
            except IntegrityError as exc:
                self._failed.add(address)
                failure = exc
                continue
            self._failed.discard(address)
            if block is not None:
                result[block] = value
        if failure:
            raise failure
        if None in blobs:
            raise MissingRecord("Storage omitted an expected record")
        return result

    # Return all verified real records for a multimap label.
    def search(self, context: Context) -> dict[tuple[int, ...], bytes]:
        if self._dictionary:
            raise TypeError("Dictionary lookups require a block")
        return self._read(context, context)

    # Select locally after validation, or report a miss when storage omits a file.
    def next(self, context: Context, block: tuple[int, ...]) -> bytes | None:
        try:
            return self._read(self._label(context, block), context).get(block)
        except MissingRecord:
            return None

    # Stop at the first miss because later blocks depend on the full preceding state.
    def recover(self, context: Context, blocks) -> list[bytes]:
        recovered = []
        for block in blocks:
            value = self.next(context, block)
            if value is None:
                break
            recovered.append(value)
            context = context.after(block)
        return recovered
