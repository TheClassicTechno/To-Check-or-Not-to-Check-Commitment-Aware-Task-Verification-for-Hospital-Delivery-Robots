"""Tests for pomdp_baselines.py. Run: python -m pytest -q"""

import numpy as np
import pytest

from belief_planner import BeliefPlanner
from pomdp_baselines import QMDPPolicy
from request_model import ACT, DELAY_PROBS, INV, RED
from simulator import (ED, J2, J4, MOVE, QUERY, Action, HospitalGraph, Position, RewardConfig,
                       make_scenario, run_episode)

GRAPH = HospitalGraph()
DELAYS = ({0: 1.0}, DELAY_PROBS, {3: 1.0})


def qmdp(delay_probs=DELAY_PROBS, cost=10, horizon=20):
    p = QMDPPolicy(delay_probs, RewardConfig(reversal_cost=cost), horizon)
    p.setup(GRAPH)
    return p


def planner(delay_probs=DELAY_PROBS, cost=10, horizon=20):
    p = BeliefPlanner(delay_probs, RewardConfig(reversal_cost=cost), horizon)
    p.setup(GRAPH)
    return p


@pytest.mark.parametrize("delay_probs", DELAYS)
def test_qmdp_is_upper_bound_on_exact_value(delay_probs):
    """QMDP assumes full observability from the next step on, so with the
    status known now, V_QMDP(t, pos, z) >= V_exact(t, pos, s=z, tau=t)."""
    q, p = qmdp(delay_probs), planner(delay_probs)
    for t in (0, 3, 8, 15, 19):
        for pos in (Position("J1"), Position(J2), Position("J3", J4, 2), Position(J4)):
            for z in (ACT, RED, INV):
                assert q.value(t, pos, z) >= p.value(t, pos, z, t, None) - 1e-9


def test_qmdp_equals_exact_value_on_last_step():
    """At t = H-1 no later information can matter, so the two coincide."""
    q, p = qmdp(), planner()
    for pos in (Position(J4), Position(J2), Position("J3", J4, 1)):
        for z in (ACT, RED, INV):
            assert np.isclose(q.value(19, pos, z), p.value(19, pos, z, 19, None))


def test_qmdp_hand_value_one_step_from_ed():
    """At J4 with z=ACT known, moving to ED is worth -1 + T[ACT] @ payoff(ED)."""
    q = qmdp()
    expected = -1 + 0.85 * 100 + 0.10 * -50 + 0.05 * -20
    assert np.isclose(q.q_mdp(10, Position(J4), ACT, Action(MOVE, ED)), expected)


@pytest.mark.parametrize("delay_probs", DELAYS)
def test_qmdp_never_queries_and_respects_guard(delay_probs):
    for seed in range(20):
        r = run_episode(qmdp(delay_probs), make_scenario(seed, 20, delay_probs=delay_probs),
                        GRAPH, RewardConfig(reversal_cost=10))
        assert r.query_count == 0  # known QMDP property: information has no value to it
        assert all(row["action"] != QUERY for row in r.trace)
