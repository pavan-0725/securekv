"""Inference attacks on SecureKV's permitted leakage (Phases T12+).

Implements: the attack suite of Proposal §8 / §10 item 3. Every attack takes
as input only the server's view (§8: "all attacks take as input only the
server's view").
Role: reads view.jsonl files via securekv.viewlog and writes results/.
Public API: see the subpackages.
Decisions applied: D15. Code here may import securekv.viewlog and nothing
else from the project (tests/test_attack_isolation.py enforces this).
"""
