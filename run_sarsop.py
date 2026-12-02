"""Solve every main-grid cell with SARSOP and evaluate the policies.

Usage:
    python run_sarsop.py --sarsop-bin PATH/pomdpsol --smoke  # default delay, reversal 10, 10 s, seeds 0-19
    python run_sarsop.py --sarsop-bin PATH/pomdpsol          # 9 cells x time limits 10 s and 60 s

pomdpsol is the reference SARSOP solver (https://github.com/AdaCompNUS/sarsop),
built separately; see writeup/juli/REPORT.md for the build steps.

SARSOP needs a discount factor below 1, so the model is written with
DISCOUNT = 0.9999. Over at most 20 steps this changes any return by under
0.2%. The bounds SARSOP reports are for that discounted problem; the
policies are evaluated undiscounted in the real simulator, like every other
policy. Next to the bounds we record the exact planner's value both
undiscounted (exact_value) and with the same discount and convention as the
file (exact_discounted_value); SARSOP's bounds must bracket the latter.
--refresh-exact recomputes both columns of an existing bounds.csv without
running the solver.

Writes results/sarsop/ (smoke_ prefix for --smoke):
    bounds.csv    per (cell, time limit): states, solver time, lower and upper
                  bound, exact planner value, number of alpha vectors
    episodes.csv  shared episode header, policy sarsop_<limit>s
    summary.csv   per (cell, policy): reward with 95% CI, success, queries
"""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from belief_planner import BeliefPlanner
from run_planner_benchmark import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                   REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy)
from sarsop_baseline import FlatModel, SARSOPPolicy, load_policy, parse_bounds
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).parent / "results" / "sarsop"
DISCOUNT = 0.9999
TIME_LIMITS = (10, 60)


def solve(bin_path, model, limit, workdir, tag):
    pomdp, policy, log = (workdir / f"{tag}.{ext}" for ext in ("pomdp", "policy", "log"))
    model.write_pomdp(pomdp, discount=DISCOUNT)
    with open(log, "w") as f:
        subprocess.run([bin_path, str(pomdp), "--timeout", str(limit), "-o", str(policy)],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return policy, parse_bounds(log.read_text())


def exact_discounted(profile, cost, graph):
    planner = BeliefPlanner(DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost), HORIZON,
                            discount=DISCOUNT)
    return planner.setup(graph)


def refresh_exact(path):
    """Recompute the exact-value columns of a saved bounds.csv."""
    rows = list(csv.DictReader(open(path)))
    graph = HospitalGraph()
    for r in rows:
        profile, cost = r["delay_profile"], int(r["reversal_cost"])
        r["exact_value"] = BeliefPlanner(DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost),
                                         HORIZON).setup(graph)
        r["exact_discounted_value"] = exact_discounted(profile, cost, graph)
        inside = float(r["lower_bound"]) - 1e-3 <= r["exact_discounted_value"] <= \
            float(r["upper_bound"]) + 1e-3
        print(f"{profile} {cost} {r['time_limit_s']}s: [{r['lower_bound']}, {r['upper_bound']}] "
              f"exact discounted {r['exact_discounted_value']:.4f} {'ok' if inside else 'OUTSIDE'}")
    fields = list(rows[0])
    write_csv(path, rows, fields)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["delay_profile"], r["reversal_cost"], r["policy"]), []).append(r)
    out = []
    for (profile, cost, name), sel in groups.items():
        reward = np.array([r["total_reward"] for r in sel], dtype=float)
        se = reward.std(ddof=1) / np.sqrt(len(reward)) if len(reward) > 1 else 0.0
        out.append({"delay_profile": profile, "reversal_cost": cost, "policy": name,
                    "episodes": len(sel), "mean_reward": reward.mean(),
                    "reward_ci_low": reward.mean() - 1.96 * se,
                    "reward_ci_high": reward.mean() + 1.96 * se,
                    "correct_delivery_rate": np.mean([r["success"] for r in sel]),
                    "queries": np.mean([r["query_count"] for r in sel]),
                    "decision_ms_per_episode": np.mean([r["decision_ms"] for r in sel])})
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sarsop-bin")
    parser.add_argument("--refresh-exact", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.refresh_exact:
        refresh_exact(OUT / ("smoke_bounds.csv" if args.smoke else "bounds.csv"))
        return
    if not args.sarsop_bin:
        parser.error("--sarsop-bin is required to solve")
    if args.smoke:
        cells, limits, seeds, prefix = [("default", 10)], (10,), SMOKE_SEEDS, "smoke_"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        limits, seeds, prefix = TIME_LIMITS, EVALUATION_SEEDS, ""
    OUT.mkdir(parents=True, exist_ok=True)
    graph, bounds, rows = HospitalGraph(), [], []
    with tempfile.TemporaryDirectory() as tmp:
        for profile, cost in cells:
            delays, rewards = DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost)
            model = FlatModel(graph, delays, rewards, HORIZON)
            exact = BeliefPlanner(delays, rewards, HORIZON).setup(graph)
            scenarios = {s: make_scenario(s, HORIZON, delay_probs=delays) for s in seeds}
            for limit in limits:
                tag = f"{profile}_{cost}_{limit}"
                policy_path, (t, lo, hi) = solve(args.sarsop_bin, model, limit, Path(tmp), tag)
                bounds.append({"delay_profile": profile, "reversal_cost": cost,
                               "time_limit_s": limit, "states": len(model.states),
                               "solver_time_s": t, "lower_bound": lo, "upper_bound": hi,
                               "exact_value": exact,
                               "exact_discounted_value": exact_discounted(profile, cost, graph),
                               "alpha_vectors": len(load_policy(policy_path)[0])})
                policy = TimedPolicy(SARSOPPolicy(model, policy_path, name=f"sarsop_{limit}s"))
                for seed, scn in scenarios.items():
                    r = run_episode(policy, scn, graph, rewards)
                    rows.append({
                        "delay_profile": profile, "reversal_cost": cost, "seed": seed,
                        "policy": policy.name, "outcome": r.outcome,
                        "total_reward": r.total_reward, "travel_steps": r.travel_steps,
                        "query_count": r.query_count, "reversals": r.reversals,
                        "success": int(r.success), "incorrect_delivery": int(r.incorrect_delivery),
                        "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
                        "episode_steps": r.steps, "decision_ms": policy.decision_ns / 1e6})
                print(f"{tag}: bounds [{lo:.3f}, {hi:.3f}] exact {exact:.3f}", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(OUT / f"{prefix}bounds.csv", bounds, list(bounds[0]))
    write_csv(OUT / f"{prefix}episodes.csv", rows, list(EPISODE_FIELDS))
    summary = summarize(rows)
    write_csv(OUT / f"{prefix}summary.csv", summary, list(summary[0]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
