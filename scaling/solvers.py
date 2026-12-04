"""General-purpose POMDP solvers (SARSOP, POMCP, DESPOT) on the scaling graphs.

Usage:
    python -m scaling.solvers --solver sarsop --budget 60 --sarsop-bin PATH/pomdpsol
    python -m scaling.solvers --solver pomcp --budget 1000
    python -m scaling.solvers --solver despot --budget 100
    python -m scaling.solvers --summary          # rebuild summary.csv from saved runs
    add --smoke for 20-node graphs 0-1, seeds 0-19 (as scaling.run --smoke) (smoke_ prefix)

Same setting as scaling/run.py: default delay, reversal cost 10, horizon 20,
20/50/100-node graphs 0-9, seeds 1000-1199, and the same scenario per seed,
so every episode pairs with the exact planner's episode in
results/scaling/episodes.csv.

Budgets: SARSOP gets `budget` seconds per graph (one solve, run serially on
an otherwise idle machine, so its times are clean). POMCP gets `budget`
simulations and DESPOT `budget` explorations per decision, both with the
setting tuned on the 7-node map (results/pomcp/tuning*.csv,
results/despot/tuning_*.csv); they are not re-tuned per graph. Their
episodes run in 8 worker processes, so their decision times are approximate.

The SARSOP export labels moves by neighbour index (sarsop_baseline.py,
move_labels="neighbors"), since one MOVE action per node would give ~100
actions. Next to SARSOP's bounds we record the exact planner's value with
the same discount (DISCOUNT in run_sarsop.py), which the bounds must bracket.

Writes results/scaling/solvers/:
    <solver>_<budget>_episodes.csv   shared header + graph_size, graph_id
    sarsop_<budget>_bounds.csv       per graph: states, actions, solve time,
                                     bounds, exact discounted value, alphas
    summary.csv                      per (graph_size, policy): reward with 95%
                                     CI, and the paired gap to the exact planner
                                     with a 95% bootstrap CI over episodes
"""

import argparse
import csv
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from belief_planner import BeliefPlanner
from checkpoint import run_resumable
from despot import DESPOTPolicy
from pomcp import POMCPPolicy
from request_model import DELAY_PROBS, T_Z
from run_planner_benchmark import EPISODE_FIELDS, TimedPolicy
from run_sarsop import DISCOUNT
from sarsop_baseline import FlatModel, SARSOPPolicy, load_policy, parse_bounds
from scaling.graphs import COMMIT_EDGE, generate_graph
from scaling.run import GRAPHS_PER_SIZE, HORIZON, REVERSAL_COST, SEEDS, SIZES
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "scaling" / "solvers"
PLANNER_EPISODES = ROOT / "results" / "scaling" / "episodes.csv"
FIELDS = list(EPISODE_FIELDS) + ["graph_size", "graph_id"]
WORKERS = 8
BOOTSTRAP_DRAWS = 2000


@lru_cache(maxsize=None)
def get_graph(size, gid):
    return HospitalGraph(edges=generate_graph(size, gid), commit_edge=COMMIT_EDGE)


@lru_cache(maxsize=None)
def get_scenario(seed):
    return make_scenario(seed, HORIZON, T_Z, DELAY_PROBS)


def episode_row(policy_name, r, timed, size, gid, seed):
    return {
        "delay_profile": "default", "reversal_cost": REVERSAL_COST, "seed": seed,
        "policy": policy_name, "outcome": r.outcome, "total_reward": r.total_reward,
        "travel_steps": r.travel_steps, "query_count": r.query_count, "reversals": r.reversals,
        "success": int(r.success), "incorrect_delivery": int(r.incorrect_delivery),
        "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
        "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
        "graph_size": size, "graph_id": gid,
    }


def run_online(job):
    """One POMCP or DESPOT episode (worker process)."""
    solver, size, gid, seed, budget, a, b = job
    graph, rewards = get_graph(size, gid), RewardConfig(reversal_cost=REVERSAL_COST)
    if solver == "pomcp":
        policy = POMCPPolicy(DELAY_PROBS, rewards, HORIZON, n_sims=budget, c=a, rollout=b,
                             seed=seed)
    else:
        policy = DESPOTPolicy(DELAY_PROBS, rewards, HORIZON, K=500, max_trials=budget, lam=a,
                              xi=0.95, default=b, seed=seed)
    policy.setup(graph)
    timed = TimedPolicy(policy)
    r = run_episode(timed, get_scenario(seed), graph, rewards)
    return episode_row(policy.name, r, timed, size, gid, seed)


def online_setting(solver, budget):
    if solver == "pomcp":
        from run_pomcp import chosen_setting
    else:
        from run_despot import chosen_setting
    return chosen_setting(budget)


def run_sarsop(bin_path, budget, cells, seeds):
    rewards = RewardConfig(reversal_cost=REVERSAL_COST)
    rows, bounds = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for size, gid in cells:
            graph = get_graph(size, gid)
            t0 = time.perf_counter()
            model = FlatModel(graph, DELAY_PROBS, rewards, HORIZON, move_labels="neighbors")
            pomdp, pol, log = (Path(tmp) / f"g.{ext}" for ext in ("pomdp", "policy", "log"))
            model.write_pomdp(pomdp, discount=DISCOUNT)
            export_s = time.perf_counter() - t0
            with open(log, "w") as f:
                subprocess.run([bin_path, str(pomdp), "--timeout", str(budget), "-o", str(pol)],
                               stdout=f, stderr=subprocess.STDOUT, check=True)
            solve_s, lo, hi = parse_bounds(log.read_text())
            exact = BeliefPlanner(DELAY_PROBS, rewards, HORIZON, discount=DISCOUNT).setup(graph)
            policy = TimedPolicy(SARSOPPolicy(model, pol, name=f"sarsop_{budget}s"))
            bounds.append({"graph_size": size, "graph_id": gid, "states": len(model.states),
                           "actions": len(model.actions), "export_s": export_s,
                           "solver_time_s": solve_s, "lower_bound": lo, "upper_bound": hi,
                           "exact_discounted_value": exact,
                           "alpha_vectors": len(load_policy(pol)[0])})
            for seed in seeds:
                r = run_episode(policy, get_scenario(seed), graph, rewards)
                rows.append(episode_row(policy.name, r, policy, size, gid, seed))
            print(f"size {size} graph {gid}: {len(model.states)} states, bounds [{lo:.2f}, "
                  f"{hi:.2f}] exact {exact:.2f}, {solve_s:.0f}s", flush=True)
    return rows, bounds


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize(prefix=""):
    """Per (graph_size, policy) reward and paired gap to the exact planner."""
    planner = {(r["graph_size"], r["graph_id"], r["seed"]): float(r["total_reward"])
               for r in csv.DictReader(open(PLANNER_EPISODES.parent / f"{prefix}episodes.csv"))
               if r["policy"] == "belief_planner"}
    rows = []
    for path in sorted(OUT.glob(f"{prefix}*_episodes.csv")):
        if not prefix and path.name.startswith("smoke_"):
            continue
        rows += list(csv.DictReader(open(path)))
    rng = np.random.default_rng(20261203)
    out = []
    for size, name in sorted({(int(r["graph_size"]), r["policy"]) for r in rows}):
        sel = [r for r in rows if int(r["graph_size"]) == size and r["policy"] == name]
        reward = np.array([float(r["total_reward"]) for r in sel])
        base = np.array([planner[(r["graph_size"], r["graph_id"], r["seed"])] for r in sel])
        diff = reward - base
        draws = rng.integers(len(diff), size=(BOOTSTRAP_DRAWS, len(diff)))
        lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
        se = reward.std(ddof=1) / np.sqrt(len(reward))
        out.append({
            "graph_size": size, "policy": name, "episodes": len(sel),
            "graphs": len({r["graph_id"] for r in sel}), "mean_reward": reward.mean(),
            "reward_ci_low": reward.mean() - 1.96 * se, "reward_ci_high": reward.mean() + 1.96 * se,
            "planner_mean_reward": base.mean(), "gap_to_planner": diff.mean(),
            "gap_ci_low": lo, "gap_ci_high": hi,
            "correct_delivery_rate": np.mean([float(r["success"]) for r in sel]),
            "queries": np.mean([float(r["query_count"]) for r in sel]),
            "decision_ms_per_episode": np.mean([float(r["decision_ms"]) for r in sel]),
        })
    write_csv(OUT / f"{prefix}summary.csv", out, list(out[0]))
    for r in out:
        print(f"{r['graph_size']:3d} {r['policy']:22s} {r['mean_reward']:7.2f}  gap "
              f"{r['gap_to_planner']:6.2f} [{r['gap_ci_low']:.2f}, {r['gap_ci_high']:.2f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", choices=("sarsop", "pomcp", "despot"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--sarsop-bin")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    prefix = "smoke_" if args.smoke else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(prefix)
        return
    if not args.solver or not args.budget:
        parser.error("--solver and --budget are required")
    sizes, n_graphs, seeds = ((20,), 2, range(20)) if args.smoke else \
        (SIZES, GRAPHS_PER_SIZE, SEEDS)
    cells = [(size, gid) for size in sizes for gid in range(n_graphs)]
    tag = f"{prefix}{args.solver}_{args.budget}"
    if args.solver == "sarsop":
        if not args.sarsop_bin:
            parser.error("--sarsop-bin is required for sarsop")
        rows, bounds = run_sarsop(args.sarsop_bin, args.budget, cells, seeds)
        write_csv(OUT / f"{tag}_bounds.csv", bounds, list(bounds[0]))
    else:
        a, b = online_setting(args.solver, args.budget)
        jobs = [(args.solver, size, gid, seed, args.budget, a, b)
                for size, gid in cells for seed in seeds]
        # Saved row by row; rerunning the same command resumes (checkpoint.py).
        rows = run_resumable(run_online, jobs, job_key=lambda j: (j[1], j[2], j[3]),
                             row_key=lambda r: (r["graph_size"], r["graph_id"], r["seed"]),
                             path=OUT / f"{tag}_partial.jsonl", workers=WORKERS)
    keys = [(r["graph_size"], r["graph_id"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(OUT / f"{tag}_episodes.csv", rows, FIELDS)
    print(f"done: {len(rows)} unique rows -> {tag}_episodes.csv")


if __name__ == "__main__":
    main()
