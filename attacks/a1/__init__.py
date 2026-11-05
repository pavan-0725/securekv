"""Attack A1: structure recovery from leakage only (Phase T12).

Implements: Proposal §8.2 A1 (adversary knowledge K0): recover each request's
prompt and output length in blocks, link the turns of multi-turn
conversations, and recover turn counts and per-turn lengths.
Role: segment splits the view into requests, count turns them into lengths
(Proposition 1 item 1), link chains turns (item 2), and a1_structure is the
CLI that writes results/<run>/a1_*.jsonl.
Public API: see segment, count, link, a1_structure.
Decisions applied: D5, D10, D11, D15.
"""
