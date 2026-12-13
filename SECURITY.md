# SecureKV security proof

## Scope and encoding

The baseline adapts Cash et al.'s additions-only dynamic Πbas with client-computed addresses, authenticated encryption and context digests. The main proof covers the unpadded logical interface. The single trusted client keeps fresh, independent 256-bit naming and encryption keys, an ordered index of blocks for each context, and a set of assigned addresses. Storage sees the operation groups and file contents. For confidentiality it follows the protocol. For integrity it may change, move, remove, or replay files.

A context contains the sharing domain, model and cache format identifier, and every preceding token block. Each field has a four-byte length, and each token occupies four bytes. A naming input appends an eight-byte slot number to the encoded context. The fixed-width slot and length-prefixed context make the naming input unambiguous. HMAC-SHA-256 maps this input to a 32-byte address.

Each real plaintext starts with a type byte and contains the SHA-256 digest of the encoded context, next block, and payload as length-prefixed fields. AES-256-GCM authenticates the address as associated data. The stored file contains a 12-byte nonce followed by the ciphertext and 16-byte tag. The client consumes counter values starting at zero and caps a run at 2^32 writes. Plaintexts are limited to 2^31 minus 1 bytes per write. These caps do not make the AEAD advantage independent of message sizes or query counts.

## Correctness

Under honest storage and without an address collision, an insert assigns a block its next slot and records the block in the private index. Repeating an insert for the same context and block preserves the first value. On search, deterministic naming reconstructs the same address for each slot, and AES-GCM correctness gives the inserted plaintext when decryption uses that address. The client compares the context digest and block with the index. As a result, an exact match returns the first value inserted for that context and block, and an absent block returns a miss.

For prefix recovery, start with the empty prefix and an empty list of states. After each hit, append the recovered state and extend the context with that block. Inductively, after j hits the context contains the first j blocks and the list contains their states in prompt order. At the first miss, recovery stops. This argument assumes that the caller's cache format supports assembling those states. The Qwen3 demo instead stores complete snapshots.

## Adaptive confidentiality

In the real game, an adversary chooses a valid `Add(context, block, value)` or `Search(context)` after each observed transcript prefix. It receives the logical operation group, including ordered addresses and file bytes for reads and writes. It can also inspect the current files, which are determined by the preceding writes. The adversary does not receive private client outputs. A `Next` lookup exposes only its underlying search within this model. The adversary outputs a bit after a finite number of queries.

In the ideal game, a trusted process executes the same logical requests and sends the simulator each operation type and its ordered event list. The events contain the read or write direction, a slot ID assigned in first-appearance order, and the number of bytes transferred. A duplicate add or empty search gives an empty event list. The simulator produces each response before the adversary chooses its next query. This leakage exposes address equality, lengths, counts, operation boundaries, and any inferences the adversary can draw from the sequence. It includes no explicit field for the continuation selected after a search.

Let q_N bound distinct naming inputs, and let q_E bound writes with q_E at most 2^32. Let the AEAD confidentiality game allow q_E left-or-right encryptions, with distinct caller-supplied nonces, caller-supplied associated data, and equal-length message pairs. Its size budget must cover the total bytes encrypted in the run. The distinguishing advantage is bounded by

```text
Adv(real, ideal) <= Adv(PRF, B1) + Adv(AEAD confidentiality, B2)
                    + q_N * (q_N - 1) / 2^257.
```

1. **Replace HMAC with a random function.** Reduction B1 uses its oracle for every naming call and runs the rest of the real client with its own encryption key. A keyed HMAC oracle gives the real distribution. A random-function oracle gives the next game. The difference is at most B1's PRF advantage under its naming query budget.
2. **Sample unused addresses.** Couple the random function and sampling without replacement until the first collision on distinct inputs. Rerunning a known input reuses its address in both games. For the i-th fresh input, even if the adversary chose it adaptively, the random-function answer has collision probability at most (i - 1) / 2^256. Summing over q_N inputs gives the collision term. The real client aborts on a collision.
3. **Encrypt zeros of the same lengths.** For each write, B2 submits the real plaintext and an equal-length zero string to its AEAD oracle. It uses the next counter nonce and the sampled address in either case. B2 maintains the true logical index to compute subsequent operation groups. It answers each read by returning the saved oracle ciphertext at that slot. Honest storage and the absence of private client outputs let B2 run this game without a decryption oracle. The difference is at most B2's multi-message AEAD confidentiality advantage.
4. **Generate the transcript from leakage.** The simulator samples one fresh encryption key and an unused uniform address for each new slot ID. On a write of length L it encrypts L minus 28 zero bytes at the next counter nonce and stores the resulting file. On each read it returns the stored address and exact file bytes. It produces the same group boundaries and empty groups. At any step, conditional on the preceding transcript and the current leakage, these are the same choices as in the zero-message game. By induction the two adaptive transcripts have the same distribution.

The triangle inequality gives the stated bound. The reductions run with the same operation budgets and file lengths as the real game. `leakage.py` implements the normalization and simulator for valid honest traces. The test checks transcript shape and replay consistency. The security conclusion relies on the PRF and AEAD assumptions.

## Ciphertext integrity

The client authenticates every returned file with the expected address and verifies the plaintext identity against its private index. If a returned nonce, address, and ciphertext triple exactly matches a triple from an authorized write, the accepted value is the one that write supplied for that slot. Moving a file to another slot changes the associated data. Any new triple that verifies at its expected address is a ciphertext forgery. Let q_V bound authenticated-decryption attempts on returned files. An integrity adversary gets up to q_E encryptions at unique nonces and up to q_V verification attempts. Its probability of producing any accepted triple outside the set of authorized writes is bounded by the AEAD ciphertext-integrity advantage for those budgets.

Storage can deny service by removing a file. An authentic file can be replayed at its original address. Records are immutable, so the prototype has no version or freshness guarantee. The test suite exercises modified tags, files copied across slots and contexts, missing files, and original files replayed at their original addresses.

A failed read marks its slot. An authorized re-add of the same logical block after failure uses a fresh slot and nonce. The client retires the old slot without overwriting its file. This assumes a trusted caller supplies the correct state on recomputation.

## Active storage and confidentiality

Extend the leakage with the identities of failed reads. First change the client to reject any response other than the exact file it wrote at that address. Until a fresh triple verifies, this produces the same failure decisions as checking authentication and record identity. The extra distinguishing cost is bounded by the ciphertext-integrity advantage above. The simulator can compare returned bytes with its own saved files and reproduce failures. With those decisions fixed, the same address and message replacements apply. This argument concerns logical responses, excluding timing and local error diagnostics.

## Static padding corollary

The client builds a fresh read-only snapshot under independent keys with n nonempty lists and public capacity P. Every record has the same public length. Real and dummy types are encrypted. The client assigns counter nonces and uploads all nP records in sorted address order. Sorting after list-ordered encryption would leak that order through the nonce counters.

Apply the same PRF, collision and encryption replacements to the whole setup. The result is a sorted set of uniformly sampled distinct addresses with equal-length encryptions of zeros under consecutive nonces. For a first nonempty search, the ordered P addresses are uniformly sampled without replacement from the unqueried files by symmetry of the random slot assignment. Later searches of that label repeat the same ordered addresses. Empty searches read nothing. A simulator given n, P, the search equality pattern and emptiness can therefore sample setup and answer adaptively with the same distribution and the baseline bound for nP writes.

This requires a server that did not see the unpadded history. It excludes updates, physical timing, operating system metadata, crash recovery, concurrency and client compromise.
