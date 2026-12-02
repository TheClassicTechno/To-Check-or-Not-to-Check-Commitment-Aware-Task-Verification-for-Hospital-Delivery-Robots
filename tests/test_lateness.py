"""Tests for the optional lateness cost (RewardConfig.lateness_cost).
Run: python -m pytest -q tests/test_lateness.py"""

import numpy as np
import pytest

from belief_planner import BeliefPlanner
from pomdp_baselines import QMDPPolicy
from request_model import ACT, DELAY_PROBS, RED
from simulator import (ALT, ED, J1, J2, J3, J4, MOVE, SUPPLY, Action, DeliveryEnv, HospitalGraph,
                       Position, RewardConfig, Scenario, make_scenario, run_episode)

H = 20
TO_ED = [Action(MOVE, n) for n in (J1, J2, J3, J4, J4, J4, ED)]  # arrives at t = 7


def scn(change_t=None, to=None):
    z = [ACT] * (H + 1)
    if change_t is not None:
        z[change_t:] = [to] * (H + 1 - change_t)
    return Scenario(tuple(z), tuple([0] * H))


def play(rewards, scenario, actions):
    env = DeliveryEnv(scenario, rewards=rewards)
    for a in actions:
        env.step(a)
    return env


def test_default_is_off():
    assert RewardConfig().lateness_cost == 0.0


def test_correct_delivery_loses_lateness_per_step():
    env = play(RewardConfig(lateness_cost=2.0), scn(), TO_ED)
    assert env.outcome == "delivered_correct_ED"
    assert env.total_reward == pytest.approx(100 - 2 * 7 - 7)


def test_correct_alt_delivery_also_decays():
    env = play(RewardConfig(lateness_cost=2.0), scn(1, RED),
               [Action(MOVE, J1), Action(MOVE, J2), Action(MOVE, ALT), Action(MOVE, ALT)])
    assert env.outcome == "delivered_correct_ALT"
    assert env.total_reward == pytest.approx(100 - 2 * 4 - 4)


def test_wrong_destination_is_not_affected():
    env = play(RewardConfig(lateness_cost=2.0), scn(2, RED), TO_ED)
    assert env.outcome == "wrong_destination"
    assert env.total_reward == pytest.approx(-50 - 7)


def test_planner_terminal_payoff_matches_simulator():
    p = BeliefPlanner(DELAY_PROBS, RewardConfig(lateness_cost=2.0), H)
    assert list(p.terminal_payoff(ED, 7)) == [100 - 14, -50, -20]
    assert list(p.terminal_payoff(ALT, 4)) == [-50, 100 - 8, -20]
    assert list(p.terminal_payoff(SUPPLY, 9)) == [-60, -60, 0]


def test_planner_value_matches_simulation_with_lateness():
    rewards = RewardConfig(reversal_cost=10, lateness_cost=2.0)
    planner, graph = BeliefPlanner(DELAY_PROBS, rewards, H), HospitalGraph()
    v0 = planner.setup(graph)
    x = np.array([run_episode(planner, make_scenario(s, H), graph, rewards).total_reward
                  for s in range(1000, 1500)])
    assert abs(x.mean() - v0) < 3 * x.std(ddof=1) / np.sqrt(len(x))


def test_qmdp_still_upper_bounds_planner_with_lateness():
    rewards = RewardConfig(lateness_cost=2.0)
    planner, qmdp, graph = BeliefPlanner(DELAY_PROBS, rewards, H), QMDPPolicy(DELAY_PROBS, rewards, H), \
        HospitalGraph()
    planner.setup(graph)
    qmdp.setup(graph)
    for t in range(0, H, 3):
        for pos in (Position(J2), Position(J4), Position(J3, J4, 1)):
            exact = planner.value(t, pos, ACT, 0, None)
            upper = float(planner.belief(ACT, 0, t) @ [qmdp.value(t, pos, z) for z in range(3)])
            assert upper >= exact - 1e-9
