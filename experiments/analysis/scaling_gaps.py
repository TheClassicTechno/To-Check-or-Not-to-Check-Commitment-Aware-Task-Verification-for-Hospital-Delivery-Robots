"""Paired gaps between the exact planner and other policies on the scaling graphs,
plus per-graph planner cost ratios, for the CS238 report.

Run from the repo root:  python experiments/analysis/scaling_gaps.py
Reads results/scaling/{episodes,graphs}.csv. Bootstrap: 2,000 resamples of the
(graph, seed) episodes with a fixed RNG seed (20261130, as in solver_table.py).
The intervals resample episodes, not graphs, so they ignore between-graph
variation.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    rewards = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "results/scaling/episodes.csv")):
        rewards[(r["graph_size"], r["policy"])][(r["graph_id"], r["seed"])] = float(r["total_reward"])
    for size in ("20", "50", "100"):
        planner = rewards[(size, "belief_planner")]
        keys = sorted(planner)
        draws = np.random.default_rng(20261130).integers(len(keys), size=(2000, len(keys)))
        for policy in ("voi_myopic", "commitment_full"):
            diff = np.array([planner[k] - rewards[(size, policy)][k] for k in keys])
            lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
            print(f"{size:>3} nodes: planner - {policy:16s} {diff.mean():6.2f} [{lo:.2f}, {hi:.2f}]")
    graphs = list(csv.DictReader(open(ROOT / "results/scaling/graphs.csv")))
    frac = [float(g["planner_states"]) / float(g["state_bound"]) for g in graphs]
    us = [float(g["belief_planner_setup_ms"]) * 1e3 / float(g["planner_states"]) for g in graphs]
    voi = [float(g["voi_myopic_total_ms"]) / 1e3 for g in graphs]
    cheaper = sum(float(g["voi_myopic_total_ms"]) < float(g["belief_planner_setup_ms"]) for g in graphs)
    print(f"states / bound per graph: {min(frac):.2f}-{max(frac):.2f}")
    print(f"setup per state per graph: {min(us):.1f}-{max(us):.1f} us")
    print(f"myopic VOI total time per graph: {min(voi):.2f}-{max(voi):.2f} s; "
          f"below planner setup on {cheaper} of {len(graphs)} graphs")


if __name__ == "__main__":
    main()
