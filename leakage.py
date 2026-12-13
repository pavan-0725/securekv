"""Normalize honest storage traces and simulate them from allowed leakage."""

import secrets

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from securekv import NONCE_BYTES, OVERHEAD


# Replace each address with its first-seen slot ID so addresses never reach the simulator.
def leakage(trace):
    slots = {}
    for operation, events in trace:
        yield (
            operation,
            tuple(
                (event.action, slots.setdefault(event.address, len(slots)), event.size)
                for event in events
            ),
        )


# Generate the ideal transcript using only grouped slot IDs and transfer lengths.
def simulate(groups):
    cipher = AESGCM(secrets.token_bytes(32))
    counter = 0
    files = {}
    addresses = set()
    for operation, events in groups:
        messages = []
        for action, slot, size in events:
            if action == "write":
                if slot in files or size < OVERHEAD:
                    raise ValueError("Invalid write leakage")
                address = secrets.token_bytes(32)
                while address in addresses:
                    address = secrets.token_bytes(32)
                addresses.add(address)
                nonce = counter.to_bytes(NONCE_BYTES, "big")
                counter += 1
                files[slot] = (
                    address,
                    nonce + cipher.encrypt(nonce, bytes(size - OVERHEAD), address),
                )
            elif action != "read":
                raise ValueError("Invalid storage action")
            address, blob = files[slot]
            if len(blob) != size:
                raise ValueError("Invalid transfer length")
            messages.append((action, address, blob))
        yield operation, tuple(messages)
