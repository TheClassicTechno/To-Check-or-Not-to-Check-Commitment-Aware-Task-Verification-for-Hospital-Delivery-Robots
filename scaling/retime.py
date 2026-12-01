"""Re-time exact-planner setup without tracemalloc: python -m scaling.retime

The first full run timed setup with tracemalloc on, which slows it ~10x.
Rewards are unaffected, so instead of re-running every episode this rebuilds
each graph's planner without tracing and rewrites results/scaling/graphs.csv:
belief_planner_setup_ms becomes the plain time, the traced time is kept as
belief_planner_setup_ms_traced, and belief_planner_total_ms is shifted to match.
"""

import csv

from belief_planner import BeliefPlanner
from request_model import DELAY_PROBS, T_Z
from scaling.graphs import COMMIT_EDGE, generate_graph
from scaling.run import HORIZON, OUT, REVERSAL_COST, timed_setup
from simulator import HospitalGraph, RewardConfig


def main():
    path = OUT / "graphs.csv"
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0])
    if "belief_planner_setup_ms_traced" in fields:
        raise SystemExit("already re-timed")
    for r in rows:
        graph = HospitalGraph(edges=generate_graph(int(r["graph_size"]), int(r["graph_id"])),
                              commit_edge=COMMIT_EDGE)
        planner = BeliefPlanner(DELAY_PROBS, RewardConfig(reversal_cost=REVERSAL_COST), HORIZON, T_Z)
        ms, _ = timed_setup(planner, graph)
        if planner.cache_size() != int(r["planner_states"]):
            raise RuntimeError(f"state count changed on {r['graph_size']}/{r['graph_id']}")
        traced = float(r["belief_planner_setup_ms"])
        r["belief_planner_setup_ms_traced"] = traced
        r["belief_planner_total_ms"] = float(r["belief_planner_total_ms"]) - traced + ms
        r["belief_planner_setup_ms"] = ms
        print(f"size {r['graph_size']} graph {r['graph_id']}: {traced / 1000:.1f}s traced -> "
              f"{ms / 1000:.1f}s plain", flush=True)
    fields.insert(fields.index("belief_planner_setup_ms") + 1, "belief_planner_setup_ms_traced")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
