"""Tests for the scaling-study graph generator. Run: python -m pytest -q"""

import pytest

from policies import InfoAgeQuery
from scaling.graphs import COMMIT_EDGE, check_graph, generate_graph, shortest
from simulator import ED, J3, J4, SUPPLY, HospitalGraph, Position, RewardConfig, make_scenario, run_episode


@pytest.mark.parametrize("n_nodes", [20, 50, 100])
def test_generated_graphs_meet_constraints(n_nodes):
    for seed in range(10):
        edges = generate_graph(n_nodes, seed)
        assert check_graph(edges) == []
        assert len({n for e in edges for n in e}) == n_nodes
        assert 7 <= shortest(edges, SUPPLY)[ED] <= 15


def test_same_seed_same_graph_and_different_seeds_differ():
    assert generate_graph(50, 3) == generate_graph(50, 3)
    assert generate_graph(50, 3) != generate_graph(50, 4)


def test_checker_rejects_shortcut_around_commitment_edge():
    edges = generate_graph(20, 0)
    dist = shortest(edges, SUPPLY)
    # J3's predecessor on the shortest route; linking it straight to J4 with
    # length 1 bypasses the length-3 commitment edge.
    neighbours = [b if a == J3 else a for a, b in edges if J3 in (a, b) and J4 not in (a, b)]
    pred = min(neighbours, key=lambda n: dist[n])
    edges[(pred, J4)] = 1
    assert "commitment edge not on a shortest SUPPLY->ED route" in check_graph(edges)


def test_checker_rejects_extra_terminal_edge():
    edges = generate_graph(20, 0)
    edges[(J3, ED)] = 3
    assert any("ED must have exactly one edge" in p for p in check_graph(edges))


def test_simulator_and_planner_agree_with_custom_graph():
    """The simulator's own shortest-route time must match the generator's."""
    edges = generate_graph(20, 1)
    g = HospitalGraph(edges=edges, commit_edge=COMMIT_EDGE)
    assert g.time_to(Position(SUPPLY), ED) == shortest(edges, SUPPLY)[ED]
    r = run_episode(InfoAgeQuery(3), make_scenario(0, 20), g, RewardConfig(reversal_cost=10))
    assert r.outcome is not None
