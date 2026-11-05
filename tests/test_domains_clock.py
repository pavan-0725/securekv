"""Tests for traces.domains and traces.clock (Phase T10)."""

from __future__ import annotations

import random
import statistics
from collections import Counter

import pytest

from securekv.params import TimingConfig
from traces.clock import conversation_starts, think_time
from traces.domains import assign_users_and_orgs, domain_for
from traces.workloads.multiturn import Conversation


def _convs(n: int) -> list[Conversation]:
    return [Conversation(conv_id=f"c{i}", user_id="", org_id="", messages=[]) for i in range(n)]


# --- users and orgs ---


def test_each_conversation_gets_its_own_user():
    convs = assign_users_and_orgs(_convs(100), n_orgs=5, rng=random.Random(0))
    assert len({c.user_id for c in convs}) == 100
    assert [c.conv_id for c in convs] == [f"c{i}" for i in range(100)]


def test_orgs_are_in_range_and_roughly_uniform():
    convs = assign_users_and_orgs(_convs(4000), n_orgs=4, rng=random.Random(1))
    counts = Counter(c.org_id for c in convs)
    assert set(counts) == {"org-0", "org-1", "org-2", "org-3"}
    assert all(800 <= v <= 1200 for v in counts.values())  # expected 1000 each


def test_assignment_is_deterministic_and_does_not_mutate_inputs():
    base = _convs(20)
    a = assign_users_and_orgs(base, n_orgs=3, rng=random.Random(9))
    b = assign_users_and_orgs(base, n_orgs=3, rng=random.Random(9))
    assert a == b
    assert all(c.user_id == "" for c in base)


def test_nonpositive_org_count_raises():
    with pytest.raises(ValueError, match="n_orgs"):
        assign_users_and_orgs(_convs(2), n_orgs=0, rng=random.Random(0))


# --- domains (D7) ---


def test_domain_per_granularity():
    (c,) = assign_users_and_orgs(_convs(1), n_orgs=1, rng=random.Random(0))
    assert domain_for(c, "global") == "global"
    assert domain_for(c, "org") == "org-0"
    assert domain_for(c, "user") == "user-0"


def test_granularity_controls_who_shares_a_domain():
    convs = assign_users_and_orgs(_convs(50), n_orgs=5, rng=random.Random(2))
    assert len({domain_for(c, "global") for c in convs}) == 1
    assert len({domain_for(c, "org") for c in convs}) == 5
    assert len({domain_for(c, "user") for c in convs}) == 50


def test_unknown_granularity_or_unassigned_ids_raise():
    (c,) = _convs(1)
    with pytest.raises(ValueError, match="granularity"):
        domain_for(c, "tenant")
    with pytest.raises(ValueError, match="no user id"):
        domain_for(c, "user")
    assert domain_for(c, "global") == "global"  # needs no assignment


# --- clock (D9) ---


def test_conversation_starts_increase_with_the_right_mean_gap():
    starts = conversation_starts(5000, rate=0.05, rng=random.Random(3))
    assert len(starts) == 5000
    assert all(a <= b for a, b in zip(starts, starts[1:]))
    gaps = [starts[0]] + [b - a for a, b in zip(starts, starts[1:])]
    assert statistics.mean(gaps) == pytest.approx(1 / 0.05, rel=0.1)


def test_conversation_starts_are_seeded():
    assert conversation_starts(10, 1.0, random.Random(4)) == conversation_starts(
        10, 1.0, random.Random(4))
    assert conversation_starts(0, 1.0, random.Random(4)) == []


@pytest.mark.parametrize("n,rate", [(-1, 1.0), (5, 0.0), (5, -2.0)])
def test_bad_start_arguments_raise(n, rate):
    with pytest.raises(ValueError):
        conversation_starts(n, rate, random.Random(0))


def test_think_time_is_exponential_with_the_configured_mean():
    rng = random.Random(5)
    timing = TimingConfig(think_time_mean=30.0)
    draws = [think_time(timing, rng) for _ in range(5000)]
    assert min(draws) >= 0
    assert statistics.mean(draws) == pytest.approx(30.0, rel=0.1)


def test_zero_think_time_mean_gives_zero():
    assert think_time(TimingConfig(think_time_mean=0.0), random.Random(0)) == 0.0
