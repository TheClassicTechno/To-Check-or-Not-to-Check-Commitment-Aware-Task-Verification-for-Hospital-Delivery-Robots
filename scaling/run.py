"""Scaling study: planner cost and policy reward on random hospital graphs.

Usage:
    python -m scaling.run --smoke   # 20-node graphs 0-1, seeds 0-19
    python -m scaling.run           # 20/50/100 nodes x 10 graphs x seeds 1000-1199
    python -m scaling.run --summary-only   # rebuild summary.csv from saved CSVs

Setting: default delay, reversal cost 10, horizon 20, T_Z. Every policy sees
the same scenario for a given seed, on every graph. Outputs (results/scaling/,
smoke_ prefix for --smoke), rewritten after every graph so a partial run
survives:
    episodes.csv   shared episode header + graph_size, graph_id
    graphs.csv     per graph: size, positions, state bound, planner states,
                   setup time, peak memory, status (ok / setup_timeout)
    summary.csv    per (graph_size, policy): setup timeouts, reward with 95%
                   CI, delivery rates, queries, decision time. A policy that
                   timed out on every graph still gets a row (episodes = 0).
Note: never_query / periodic / info_age / commitment re-run the simulator's
Bellman-Ford shortest-route code at every step (simulator.py is read-only),
so their decision_ms grows with graph size for reasons unrelated to planning.
"""

import argparse
import csv
import signal
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from belief_planner import BeliefPlanner, num_positions, state_bound
from commitment_policy import CommitmentPolicy
from policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from request_model import DELAY_PROBS, T_Z
from run_planner_benchmark import EPISODE_FIELDS, TimedPolicy
from scaling.graphs import COMMIT_EDGE, generate_graph
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).resolve().parent.parent / "results" / "scaling"
HORIZON, REVERSAL_COST, DELAY_PROFILE = 20, 10, "default"
SIZES, GRAPHS_PER_SIZE, SEEDS = (20, 50, 100), 10, range(1000, 1200)
SETUP_LIMIT_S = 600
POLICY_NAMES = ("belief_planner", "qmdp", "voi_myopic", "never_query", "periodic_3",
                "info_age_3", "commitment_full")  # make_policies() order; checked in tests


class SetupTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise SetupTimeout()


def timed_setup(policy, graph, track_memory=False):
    """Build a policy's value table under the time limit.
    Returns (setup_ms, peak_mb or None); raises SetupTimeout."""
    if track_memory:
        tracemalloc.start()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(SETUP_LIMIT_S)
    start = perf_counter_ns()
    try:
        policy.setup(graph)
    finally:
        signal.alarm(0)
        peak = tracemalloc.get_traced_memory()[1] / 1e6 if track_memory else None
        if track_memory:
            tracemalloc.stop()
    return (perf_counter_ns() - start) / 1e6, peak


def make_policies(rewards):
    return [
        BeliefPlanner(DELAY_PROBS, rewards, HORIZON, T_Z),
        QMDPPolicy(DELAY_PROBS, rewards, HORIZON, T_Z),
        VOIMyopicPolicy(DELAY_PROBS, rewards, HORIZON, T_Z),
        NeverQuery(), PeriodicQuery(3), InfoAgeQuery(3),
        CommitmentPolicy(rewards, DELAY_PROBS, horizon=HORIZON, info_age_threshold=3),
    ]


def run_graph(size, gid, seeds, scenarios):
    edges = generate_graph(size, gid)
    graph = HospitalGraph(edges=edges, commit_edge=COMMIT_EDGE)
    rewards = RewardConfig(reversal_cost=REVERSAL_COST)
    info = {"graph_size": size, "graph_id": gid, "nodes": len(graph.adj), "edges": len(edges),
            "positions": num_positions(graph),
            "state_bound": state_bound(graph, HORIZON, DELAY_PROBS), "status": "ok"}
    rows = []
    for policy in make_policies(rewards):
        if hasattr(policy, "setup"):
            try:
                ms, _ = timed_setup(policy, graph)
            except SetupTimeout:
                info["status"] = (f"{info['status']};" if info["status"] != "ok" else "") + \
                    f"setup_timeout:{policy.name}"
                continue  # logged in graphs.csv, never dropped silently
            info[f"{policy.name}_setup_ms"] = ms
            if policy.name == "belief_planner":
                info["planner_states"] = policy.cache_size()
                # tracemalloc slows setup ~10x, so memory gets its own untimed pass.
                info["planner_peak_mb"] = timed_setup(
                    BeliefPlanner(DELAY_PROBS, rewards, HORIZON, T_Z), graph, track_memory=True)[1]
        timed, total_ns = TimedPolicy(policy), 0
        for seed in seeds:
            r = run_episode(timed, scenarios[seed], graph, rewards)
            rows.append({
                "delay_profile": DELAY_PROFILE, "reversal_cost": REVERSAL_COST, "seed": seed,
                "policy": policy.name, "outcome": r.outcome, "total_reward": r.total_reward,
                "travel_steps": r.travel_steps, "query_count": r.query_count,
                "reversals": r.reversals, "success": int(r.success),
                "incorrect_delivery": int(r.incorrect_delivery),
                "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
                "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
                "graph_size": size, "graph_id": gid,
            })
            total_ns += timed.decision_ns
        # Setup plus every decision: the fair cost for lazily built tables.
        info[f"{policy.name}_total_ms"] = info.get(f"{policy.name}_setup_ms", 0.0) + total_ns / 1e6
    return rows, info


def summarize(rows, graphs):
    """One row per (graph_size, policy), including policies whose setup timed
    out on every graph of that size; setup_timeouts counts those graphs."""
    out = []
    for size in sorted({int(g["graph_size"]) for g in graphs}):
        for name in POLICY_NAMES:
            timeouts = sum(f"setup_timeout:{name}" in g["status"].split(";")
                           for g in graphs if int(g["graph_size"]) == size)
            sel = [r for r in rows if int(r["graph_size"]) == size and r["policy"] == name]
            if not sel:
                out.append({"graph_size": size, "policy": name, "episodes": 0, "graphs": 0,
                            "setup_timeouts": timeouts})
                continue
            reward = np.array([float(r["total_reward"]) for r in sel])
            se = reward.std(ddof=1) / np.sqrt(len(reward)) if len(reward) > 1 else 0.0
            out.append({
                "graph_size": size, "policy": name, "episodes": len(sel),
                "graphs": len({r["graph_id"] for r in sel}), "setup_timeouts": timeouts,
                "mean_reward": reward.mean(),
                "reward_ci_low": reward.mean() - 1.96 * se, "reward_ci_high": reward.mean() + 1.96 * se,
                "correct_delivery_rate": np.mean([float(r["success"]) for r in sel]),
                "incorrect_delivery_rate": np.mean([float(r["incorrect_delivery"]) for r in sel]),
                "queries": np.mean([float(r["query_count"]) for r in sel]),
                "reversals": np.mean([float(r["reversals"]) for r in sel]),
                "decision_ms_per_episode": np.mean([float(r["decision_ms"]) for r in sel]),
            })
    return out


SUMMARY_FIELDS = ["graph_size", "policy", "episodes", "graphs", "setup_timeouts", "mean_reward",
                  "reward_ci_low", "reward_ci_high", "correct_delivery_rate",
                  "incorrect_delivery_rate", "queries", "reversals", "decision_ms_per_episode"]


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summary-only", action="store_true",
                        help="rebuild summary.csv from the saved episodes and graphs CSVs")
    args = parser.parse_args()
    sizes, n_graphs, seeds, prefix = ((20,), 2, range(20), "smoke_") if args.smoke else \
        (SIZES, GRAPHS_PER_SIZE, SEEDS, "")
    if args.summary_only:
        rows = list(csv.DictReader(open(OUT / f"{prefix}episodes.csv")))
        graphs = list(csv.DictReader(open(OUT / f"{prefix}graphs.csv")))
        write_csv(OUT / f"{prefix}summary.csv", summarize(rows, graphs), SUMMARY_FIELDS)
        print(f"rebuilt {prefix}summary.csv from {len(rows)} rows, {len(graphs)} graphs")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    scenarios = {s: make_scenario(s, HORIZON, T_Z, DELAY_PROBS) for s in seeds}
    rows, graphs = [], []
    graph_fields = ["graph_size", "graph_id", "nodes", "edges", "positions", "state_bound",
                    "planner_states", "planner_peak_mb", "belief_planner_setup_ms",
                    "qmdp_setup_ms", "voi_myopic_setup_ms", "belief_planner_total_ms",
                    "qmdp_total_ms", "voi_myopic_total_ms", "never_query_total_ms",
                    "periodic_3_total_ms", "info_age_3_total_ms", "commitment_full_total_ms",
                    "status"]
    for size in sizes:
        for gid in range(n_graphs):
            g_rows, info = run_graph(size, gid, seeds, scenarios)
            rows += g_rows
            graphs.append(info)
            write_csv(OUT / f"{prefix}episodes.csv", rows, list(EPISODE_FIELDS) + ["graph_size", "graph_id"])
            write_csv(OUT / f"{prefix}graphs.csv", graphs, graph_fields)
            write_csv(OUT / f"{prefix}summary.csv", summarize(rows, graphs), SUMMARY_FIELDS)
            print(f"size {size} graph {gid}: P={info['positions']} states={info.get('planner_states')} "
                  f"setup={info.get('belief_planner_setup_ms', float('nan')) / 1000:.1f}s "
                  f"status={info['status']} rows={len(rows)}", flush=True)
    keys = [(r["graph_size"], r["graph_id"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    print(f"done: {len(rows)} unique rows, {len(graphs)} graphs")


if __name__ == "__main__":
    main()
