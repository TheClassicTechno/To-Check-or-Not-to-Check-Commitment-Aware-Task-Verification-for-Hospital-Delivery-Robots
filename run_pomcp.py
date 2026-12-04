"""Evaluate POMCP (pomcp.py) against the exact planner.

Usage:
    python run_pomcp.py --tune [--tune-sims N]  # pick c and rollout for budget N on seeds 0-199
    python run_pomcp.py --smoke   # chosen setting, default delay, reversal 10, seeds 0-19
    python run_pomcp.py           # chosen setting, main grid, seeds 1000-1499, each budget

Tuning uses seeds 0-199, which are disjoint from the evaluation seeds, at
the default delay and reversal cost 10. Each simulation budget is tuned
separately (--tune --tune-sims N), and its best (c, rollout) by mean reward
is used for every evaluation run at that budget.
Episodes run in parallel worker processes. Each episode's POMCP is seeded
with the episode seed, so results do not depend on scheduling. decision_ms
is measured inside each worker; with several workers sharing the CPU it is
approximate.

Writes results/pomcp/: tuning.csv, episodes.csv (shared header), summary.csv
(smoke_ prefix for --smoke).
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pomcp import ROLLOUTS, POMCPPolicy
from run_planner_benchmark import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                   REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy)
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).parent / "results" / "pomcp"
TUNE_SEEDS = range(0, 200)
TUNE_C = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
TUNE_SIMS = 1000
BUDGETS = (100, 1000, 10000)
WORKERS = 8
GRAPH = HospitalGraph()


def run_one(job):
    profile, cost, seed, n_sims, c, rollout = job
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost)
    policy = POMCPPolicy(delay_probs, rewards, HORIZON, n_sims=n_sims, c=c, rollout=rollout,
                         seed=seed)
    policy.setup(GRAPH)
    timed = TimedPolicy(policy)
    r = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delay_probs), GRAPH, rewards)
    return {
        "delay_profile": profile, "reversal_cost": cost, "seed": seed, "policy": policy.name,
        "outcome": r.outcome, "total_reward": r.total_reward, "travel_steps": r.travel_steps,
        "query_count": r.query_count, "reversals": r.reversals, "success": int(r.success),
        "incorrect_delivery": int(r.incorrect_delivery),
        "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
        "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
        "c": c, "n_sims": n_sims, "rollout": rollout,
    }


def run_jobs(jobs):
    with Pool(WORKERS) as pool:
        return pool.map(run_one, jobs, chunksize=4)


def summarize(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, sel in groups.items():
        reward = np.array([r["total_reward"] for r in sel], dtype=float)
        se = reward.std(ddof=1) / np.sqrt(len(reward)) if len(reward) > 1 else 0.0
        out.append(dict(zip(keys, key)) | {
            "episodes": len(sel), "mean_reward": reward.mean(),
            "reward_ci_low": reward.mean() - 1.96 * se, "reward_ci_high": reward.mean() + 1.96 * se,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "decision_ms_per_episode": np.mean([r["decision_ms"] for r in sel]),
        })
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def tuning_path(n_sims):
    return OUT / ("tuning.csv" if n_sims == TUNE_SIMS else f"tuning_{n_sims}.csv")


def chosen_setting(n_sims):
    """Best (c, rollout) for this budget, from its own tuning run on the
    held-out seeds (a constant tuned at one budget does not transfer: c=10
    is best at 1,000 simulations but c=100 is far better at 10,000)."""
    path = tuning_path(n_sims)
    if not path.exists():
        raise SystemExit(f"{path} missing: run --tune --tune-sims {n_sims} first")
    rows = list(csv.DictReader(open(path)))
    best = max(rows, key=lambda r: float(r["mean_reward"]))
    return float(best["c"]), best["rollout"]


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--tune-sims", type=int, default=TUNE_SIMS,
                        help="simulations per decision while tuning (output tuning_<n>.csv "
                             "unless it is the default)")
    parser.add_argument("--tune-c", type=float, nargs="+", default=list(TUNE_C))
    parser.add_argument("--tune-rollouts", nargs="+", default=list(ROLLOUTS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.tune:
        jobs = [("default", 10, s, args.tune_sims, c, ro) for c in args.tune_c
                for ro in args.tune_rollouts for s in TUNE_SEEDS]
        summary = summarize(run_jobs(jobs), ["rollout", "c"])
        name = "tuning.csv" if args.tune_sims == TUNE_SIMS else f"tuning_{args.tune_sims}.csv"
        write_csv(OUT / name, summary, list(summary[0]))
        for r in sorted(summary, key=lambda r: -r["mean_reward"]):
            print(f"{r['rollout']:7s} c={r['c']:5.0f} reward={r['mean_reward']:6.2f} "
                  f"[{r['reward_ci_low']:.1f}, {r['reward_ci_high']:.1f}]")
        return

    if args.smoke:
        cells, seeds, budgets, prefix = [("default", 10)], SMOKE_SEEDS, [TUNE_SIMS], "smoke_"
    else:
        cells = [(p, cost) for p in DELAY_PROFILES for cost in REVERSAL_COSTS]
        seeds, budgets, prefix = EVALUATION_SEEDS, args.budgets, ""
    rows = []
    for n_sims in budgets:
        c, rollout = chosen_setting(n_sims)
        jobs = [(p, cost, s, n_sims, c, rollout) for p, cost in cells for s in seeds]
        rows += run_jobs(jobs)
        print(f"budget {n_sims} (c={c}, rollout={rollout}): {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(OUT / f"{prefix}episodes.csv", rows, list(EPISODE_FIELDS))
    summary = summarize(rows, ["delay_profile", "reversal_cost", "policy"])
    write_csv(OUT / f"{prefix}summary.csv", summary, list(summary[0]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
