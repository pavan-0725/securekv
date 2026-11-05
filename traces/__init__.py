"""Trace generation: datasets -> tokenised requests -> protocol runs (Phases T9-T11).

Implements: the trace generator of Proposal §10 item 2, which replays datasets
through the access protocol (§4.2) and logs the server's view.
Role: produces logs/<run>/{view,truth}.jsonl for attacks and evaluation.
Public API: see the submodules.
Decisions applied: D1, D15.
"""
