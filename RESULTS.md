# SecureKV | December experiment results

**Fixed padding removed the direct count signal for nonempty searches.** With five continuations and capacity eight, all three configurations recovered the same 16 blocks in 19 lookups. Padding cost 3.43× the dictionary's storage and 9× its transfer. The unpadded multimap used the same storage as the dictionary and transferred 3.125× as much.

The [figure directory](output/december/) contains vector PDF and SVG files, 320 dpi PNGs and a [24-row measurement table](output/december/measurements.csv). Figures 1 to 3 and Table 2 cover the main experiments. Figures 4 and 5 are supplemental. The earlier final-report PDF predates this run.

## Synthetic block experiments (Sections 6.1 to 6.3)

Each deterministic trace has three nonempty lists. The root has one block, its child has F continuations, and one continuation has a single cached tail. Queries include every branch, the cached tail and three prompts that miss. Lookup stops at the first miss. The hit rate uses attempted block lookups, excluding subsequent blocks. Each configuration reads the same logical data and prompts with independent keys.

Each file contains a 4,096-byte mock state, 16 bytes of token IDs, a 32-byte context digest, 13 bytes of framing, a 12-byte nonce and a 16-byte tag. **Every encrypted file is 4,185 bytes**, including dummy files. Storage sums file lengths and transfer sums returned file bytes, excluding request addresses, filesystem allocation and client memory. The experiment checks both the stored file totals and every recovered payload against the expected values.

**Table 1. Encrypted bytes by trace and padding capacity.** D denotes the dictionary, M the multimap and P the padded multimap. D and M have identical storage. Each row includes first-miss traffic. Repeated D and M columns provide the same baseline for each choice of capacity.

| F | Capacity | Hits / lookups | D and M stored | P stored | D fetched | M fetched | P fetched |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 10/13 | 16,740 | 25,110 | 41,850 | 71,145 | 100,440 |
| 2 | 4 | 10/13 | 16,740 | 50,220 | 41,850 | 71,145 | 200,880 |
| 2 | 8 | 10/13 | 16,740 | 100,440 | 41,850 | 71,145 | 401,760 |
| 5 | 5 | 16/19 | 29,295 | 62,775 | 66,960 | 209,250 | 376,650 |
| 5 | 8 | 16/19 | 29,295 | 100,440 | 66,960 | 209,250 | 602,640 |
| 5 | 10 | 16/19 | 29,295 | 125,550 | 66,960 | 209,250 | 753,300 |
| 8 | 8 | 22/25 | 41,850 | 100,440 | 92,070 | 422,685 | 803,520 |
| 8 | 16 | 22/25 | 41,850 | 200,880 | 92,070 | 422,685 | 1,607,040 |

[Figure 1. Response volume](output/december/01_response_volume.pdf). Across three fresh snapshots at fixed capacity eight, the unpadded count equaled the true list size. Padded lists of sizes 1, 2, 5 and 8 all returned eight records. Empty searches returned zero. The server can link repeated searches. The result assumes the server never observed the original insertions.

[Figure 2. Cost relative to the encrypted dictionary](output/december/02_overhead.pdf). The eight settings cover the minimum capacity, twice that capacity and a common capacity of eight, with duplicates removed. At F = 8, increasing capacity from 8 to 16 doubled both padded storage and traffic without changing any hits. No run exceeded capacity. A separate unit test rejected capacity one for a two-record list before any files were created.

[Figure 3. Traffic on hits and first misses](output/december/03_miss_cost.pdf). For F = 5 and capacity eight, the dictionary, multimap and padded multimap fetched 16, 44 and 128 records on hits. First misses added 0, 6 and 16 records respectively. Two misses queried populated lists and the third queried an empty list. With F = 8 and capacity 16, first misses alone transferred 133,920 padded bytes. [Raw traces and totals](synthetic_results.json)

## Qwen3 restoration (Section 6.4)

**Table 2. Main Qwen3 run.** The six-token prefix “Write a short story about a” was extended by one token. The client saved both complete prompt caches under the common prefix. After restoration it supplied only the six-token suffix “ in a forest. Story:” and generated ten greedy tokens. The full-prefill control received the identical concatenated token IDs.

| Continuation | ID | Tokens reused | Bytes fetched per search | Greedy IDs equal to full prefill |
|---|---:|---:|---:|---:|
| fox | 38835 | 7 | 58,736,202 | 10/10 |
| cat | 8251 | 7 | 58,736,202 | 10/10 |

The two encrypted snapshots together occupied **58,736,202 bytes**. Each search fetched both, for 117,472,404 bytes over the two successful lookups. A separate altered-tag trial failed authentication before loading. The [main JSON](qwen_results.json) records the IDs and pinned Qwen3-0.6B-MLX-4bit revision. The run used Apple Silicon, Python 3.13.15, MLX 0.32.5 and MLX-LM 0.32.2. Full snapshots duplicate earlier state, so these bytes cannot be interpreted as per-block costs or latency savings.

## Integrity checks and scope

All 15 unit tests passed. Altered tags, copied ciphertexts across slots or contexts and corrupted dummies caused rejection. A missing file caused a miss, an original file replayed at its address returned the correct value, and re-adding a failed block used a fresh address. The tests also checked upload order, nonce order, immutable snapshots, duplicate adds, address collisions and the simulator's replay behavior. These checks exercise the implementation. The [security argument](SECURITY.md) states the assumptions.

## Supplemental stress tests

[Figure 4. Longer Qwen3 prefixes](output/december/04_qwen.pdf). Four cache lengths, two continuations and two suffix lengths (1 and 28 tokens) yielded 16 trials. All 16 restored snapshots matched their original SHA-256 digest. Fifteen matched all ten full-prefill IDs. With 256 cached tokens, “cat” and the long suffix, token six was 304 after restoration and 4124 after full prefill. An in-memory split reproduced the entire restored sequence without serialization or encryption. The numerical cause remains unresolved. Two snapshots occupied 58,736,202 bytes at 32, 128 and 256 cached tokens and 117,456,518 at 512. File length can reveal size classes. [All comparisons and control](qwen_followup_results.json)

[Figure 5. Skewed requests](output/december/05_skew.pdf). The cache held 128 records across 33 lists. Each trace had 513 hits in 515 lookups. Directing 224 prompts to a one-record second list versus a 32-record list raised unpadded transfer from 16.72× to 30.32× the dictionary. Both traces also read the 32-record root. Padding to 32 used 8.25× storage and 32.12× transfer in both cases. [Skewed workload data](synthetic_followup_results.json)
