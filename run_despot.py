"""Evaluate DESPOT (despot.py) against the exact planner.

Usage:
    python run_despot.py --tune [--tune-trials N]  # pick lambda and default policy for budget N
    python run_despot.py --smoke   # chosen setting, default delay, reversal 10, seeds 0-19
    python run_despot.py           # chosen setting, main grid, seeds 1000-1499, each budget

Parameters follow the paper's experiments (Ye et al., JAIR 2017, Sec. 6):
K = 500 scenarios and xi = 0.95 are fixed, and the regularisation lambda is
picked from {0, 0.01, 0.1, 1, 10} on training seeds kept apart from the test
seeds. We also pick the default policy (to_ed or the paper's mode-MDP).
The paper stops on a time limit per step; we stop after a fixed number of
explorations (trials) so the results do not depend on machine load, and we
report the time.

Tuning uses seeds 0-199, which are disjoint from the evaluation seeds, at the
default delay and reversal cost 10. Each budget is tuned separately.
Episodes run in parallel worker processes, and each episode's DESPOT is
seeded with the episode seed. decision_ms is measured inside each worker;
with several workers sharing the CPU it is approximate.

Writes results/despot/: tuning_<trials>.csv, episodes.csv (shared header),
summary.csv (smoke_ prefix for --smoke). Evaluation rows are also appended to
partial_<trials>.jsonl as they finish, so an interrupted run resumes when
rerun (delete those files to start over).
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from checkpoint import run_resumable
from despot import DEFAULTS, DESPOTPolicy
from run_planner_benchmark import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                   REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy)
from run_pomcp import summarize, write_csv
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).parent / "results" / "despot"
TUNE_SEEDS = range(0, 200)
TUNE_LAMBDA = (0.0, 0.01, 0.1, 1.0, 10.0)
K = 500
XI = 0.95
BUDGETS = (100, 1000)
# The 1,000-trial setting costs ~50 s per episode on 8 workers, so it runs at
# reversal cost 10 only (the cells of the solver comparison table); 100 trials
# runs on the whole grid.
BUDGET_COSTS = {100: REVERSAL_COSTS, 1000: (10,)}
WORKERS = 8
GRAPH = HospitalGraph()


def run_one(job):
    profile, cost, seed, trials, lam, default = job
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost)
    policy = DESPOTPolicy(delay_probs, rewards, HORIZON, K=K, max_trials=trials, lam=lam, xi=XI,
                          default=default, seed=seed)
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
        "lam": lam, "max_trials": trials, "default": default,
        "mean_trials": float(np.mean(policy.trials)),
    }


def run_jobs(jobs):
    with Pool(WORKERS) as pool:
        return pool.map(run_one, jobs, chunksize=2)


def tuning_path(trials):
    return OUT / f"tuning_{trials}.csv"


def chosen_setting(trials):
    """Best (lambda, default) for this budget, from its own tuning run."""
    path = tuning_path(trials)
    if not path.exists():
        raise SystemExit(f"{path} missing: run --tune --tune-trials {trials} first")
    rows = list(csv.DictReader(open(path)))
    best = max(rows, key=lambda r: float(r["mean_reward"]))
    return float(best["lam"]), best["default"]


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--tune-trials", type=int, default=BUDGETS[0])
    parser.add_argument("--tune-lambda", type=float, nargs="+", default=list(TUNE_LAMBDA))
    parser.add_argument("--tune-defaults", nargs="+", default=list(DEFAULTS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.tune:
        jobs = [("default", 10, s, args.tune_trials, lam, d) for lam in args.tune_lambda
                for d in args.tune_defaults for s in TUNE_SEEDS]
        summary = summarize(run_jobs(jobs), ["default", "lam"])
        write_csv(tuning_path(args.tune_trials), summary, list(summary[0]))
        for r in sorted(summary, key=lambda r: -r["mean_reward"]):
            print(f"{r['default']:8s} lam={r['lam']:<5} reward={r['mean_reward']:6.2f} "
                  f"[{r['reward_ci_low']:.1f}, {r['reward_ci_high']:.1f}]")
        return

    if args.smoke:
        cells, seeds, budgets, prefix = [("default", 10)], SMOKE_SEEDS, [BUDGETS[0]], "smoke_"
    else:
        cells = None
        seeds, budgets, prefix = EVALUATION_SEEDS, args.budgets, ""
    rows = []
    for trials in budgets:
        lam, default = chosen_setting(trials)
        sel = cells or [(p, cost) for p in DELAY_PROFILES
                        for cost in BUDGET_COSTS.get(trials, REVERSAL_COSTS)]
        jobs = [(p, cost, s, trials, lam, default) for p, cost in sel for s in seeds]
        # Saved row by row; rerunning the same command resumes (checkpoint.py).
        rows += run_resumable(run_one, jobs, job_key=lambda j: (j[0], j[1], j[2]),
                              row_key=lambda r: (r["delay_profile"], r["reversal_cost"], r["seed"]),
                              path=OUT / f"{prefix}partial_{trials}.jsonl", workers=WORKERS)
        print(f"budget {trials} (lambda={lam}, default={default}): {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(OUT / f"{prefix}episodes.csv", rows, list(EPISODE_FIELDS))
    summary = summarize(rows, ["delay_profile", "reversal_cost", "policy"])
    for s in summary:  # explorations per decision actually used (the root gap can close early)
        s["trials_per_decision"] = np.mean([r["mean_trials"] for r in rows if
                                            (r["delay_profile"], r["reversal_cost"], r["policy"]) ==
                                            (s["delay_profile"], s["reversal_cost"], s["policy"])])
    write_csv(OUT / f"{prefix}summary.csv", summary, list(summary[0]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
