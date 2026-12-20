# Synthetic results

Parameters: {'ks': [1, 2, 4, 8], 'h': 3, 'B': 16, 'kv_bytes_per_token': 114688, 'queries': 24, 'seed': 666}

| k | Configuration | Hit rate | Correct/hits | Misses | Stored | ×dict | Transferred | ×dict | Volumes seen |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Encrypted dictionary | 0.833 | 5/5 | 1 | 5.3 MB | 1.00 | 8.8 MB | 1.00 | 0, 1 |
| 1 | Encrypted multimap | 0.833 | 5/5 | 1 | 5.3 MB | 1.00 | 10.5 MB | 1.20 | 1 |
| 1 | Padded, P = 1 | 0.833 | 5/5 | 1 | 5.3 MB | 1.00 | 10.5 MB | 1.20 | 1 |
| 1 | Padded, P = 2 | 0.833 | 5/5 | 1 | 10.5 MB | 2.00 | 21.0 MB | 2.40 | 2 |
| 2 | Encrypted dictionary | 0.833 | 15/15 | 3 | 12.3 MB | 1.00 | 26.3 MB | 1.00 | 0, 1 |
| 2 | Encrypted multimap | 0.833 | 15/15 | 3 | 12.3 MB | 1.00 | 49.0 MB | 1.87 | 1, 2 |
| 2 | Padded, P = 2 | 0.833 | 15/15 | 3 | 17.5 MB | 1.43 | 63.0 MB | 2.40 | 2 |
| 2 | Padded, P = 4 | 0.833 | 15/15 | 3 | 35.0 MB | 2.86 | 126.0 MB | 4.80 | 4 |
| 4 | Encrypted dictionary | 0.833 | 55/55 | 11 | 38.5 MB | 1.00 | 96.3 MB | 1.00 | 0, 1 |
| 4 | Encrypted multimap | 0.833 | 55/55 | 11 | 38.5 MB | 1.00 | 304.5 MB | 3.16 | 1, 2, 3, 4 |
| 4 | Padded, P = 4 | 0.833 | 55/55 | 11 | 84.0 MB | 2.18 | 462.0 MB | 4.80 | 4 |
| 4 | Padded, P = 8 | 0.833 | 55/55 | 11 | 168.0 MB | 4.36 | 924.1 MB | 9.60 | 8 |
| 8 | Encrypted dictionary | 0.833 | 120/120 | 24 | 203.0 MB | 1.00 | 210.0 MB | 1.00 | 0, 1 |
| 8 | Encrypted multimap | 0.833 | 120/120 | 24 | 203.0 MB | 1.00 | 1.3 GB | 6.52 | 7 values |
| 8 | Padded, P = 7 | 0.833 | 120/120 | 24 | 355.3 MB | 1.75 | 1.7 GB | 8.40 | 7 |
| 8 | Padded, P = 14 | 0.833 | 120/120 | 24 | 710.6 MB | 3.50 | 3.4 GB | 16.80 | 14 |

Tamper checks: {'modified': {'served': False, 'rejected': 3}, 'misplaced': {'rejected': 2}, 'missing': {'served': False, 'missing': 3}}
