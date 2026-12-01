"""Run the QMDP and myopic-VOI baselines on the shared grid.

Usage:
    python run_pomdp_baselines.py --smoke   # default delay, c_rev 10, seeds 0-19
    python run_pomdp_baselines.py           # 9 cells x 500 seeds x 2 policies = 9,000 rows

Writes results/pomdp_baselines/{episodes,summary,setup_times}.csv (smoke_ prefix
for the smoke run). Table-building time is kept out of decision_ms.
"""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from run_planner_benchmark import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                   REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy, write_csv)
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).parent / "results" / "pomdp_baselines"
POLICIES = {"qmdp": QMDPPolicy, "voi_myopic": VOIMyopicPolicy}


def episode_row(profile, cost, seed, name, r, timed):
    return {
        "delay_profile": profile, "reversal_cost": cost, "seed": seed, "policy": name,
        "outcome": r.outcome, "total_reward": r.total_reward, "travel_steps": r.travel_steps,
        "query_count": r.query_count, "reversals": r.reversals, "success": int(r.success),
        "incorrect_delivery": int(r.incorrect_delivery),
        "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
        "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
    }


def run_cell(profile, cost, seeds, graph):
    rewards = RewardConfig(reversal_cost=cost)
    delay_probs = DELAY_PROFILES[profile]
    scenarios = {s: make_scenario(s, HORIZON, delay_probs=delay_probs) for s in seeds}
    rows, setups = [], []
    for name, cls in POLICIES.items():
        policy = cls(delay_probs, rewards, HORIZON)
        start = perf_counter_ns()
        policy.setup(graph)
        setups.append({"delay_profile": profile, "reversal_cost": cost, "policy": name,
                       "setup_ms": (perf_counter_ns() - start) / 1e6})
        timed = TimedPolicy(policy)
        for seed, scenario in scenarios.items():
            r = run_episode(timed, scenario, graph, rewards)
            rows.append(episode_row(profile, cost, seed, name, r, timed))
    return rows, setups


def summarize(rows):
    out = []
    keys = sorted({(r["delay_profile"], r["reversal_cost"], r["policy"]) for r in rows})
    for profile, cost, name in keys:
        sel = [r for r in rows if (r["delay_profile"], r["reversal_cost"], r["policy"]) == (profile, cost, name)]
        reward = np.array([r["total_reward"] for r in sel])
        se = reward.std(ddof=1) / np.sqrt(len(reward))
        out.append({
            "delay_profile": profile, "reversal_cost": cost, "policy": name, "episodes": len(sel),
            "mean_reward": reward.mean(), "reward_ci_low": reward.mean() - 1.96 * se,
            "reward_ci_high": reward.mean() + 1.96 * se,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "incorrect_delivery_rate": np.mean([r["incorrect_delivery"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "reversals": np.mean([r["reversals"] for r in sel]),
            "decision_ms_per_episode": np.mean([r["decision_ms"] for r in sel]),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        cells, seeds, prefix = [("default", 10)], SMOKE_SEEDS, "smoke_"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        seeds, prefix = EVALUATION_SEEDS, ""

    OUT.mkdir(parents=True, exist_ok=True)
    graph = HospitalGraph()
    rows, setups = [], []
    for profile, cost in cells:
        cell_rows, cell_setups = run_cell(profile, cost, seeds, graph)
        rows += cell_rows
        setups += cell_setups

    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    expected = len(cells) * len(seeds) * len(POLICIES)
    if len(keys) != len(set(keys)) or len(keys) != expected:
        raise RuntimeError(f"expected {expected} unique rows, got {len(keys)} ({len(set(keys))} unique)")

    summary = summarize(rows)
    for s in summary:
        print(f"{s['delay_profile']:>9} c_rev={s['reversal_cost']:>2} {s['policy']:<10} "
              f"reward {s['mean_reward']:7.2f} [{s['reward_ci_low']:.2f}, {s['reward_ci_high']:.2f}]  "
              f"correct {s['correct_delivery_rate']:.3f}  queries {s['queries']:.2f}")
    write_csv(OUT / f"{prefix}episodes.csv", rows, EPISODE_FIELDS)
    write_csv(OUT / f"{prefix}summary.csv", summary)
    write_csv(OUT / f"{prefix}setup_times.csv", setups)
    print(f"verified {len(rows)} unique rows -> {OUT / f'{prefix}episodes.csv'}")


if __name__ == "__main__":
    main()
