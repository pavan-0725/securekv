"""Evaluation of attacks against ground truth (Phase T13).

Implements: the measurement side of Proposal §8.2 ("the attack quantifies how
precisely [the structure] is revealed").
Role: the only code besides the trace generator that reads truth.jsonl
(decisions D15); compares attack outputs in results/ with logs/.
Public API: see eval_a1 and plot_a1.
Decisions applied: D15, D16.
"""
