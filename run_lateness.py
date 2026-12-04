"""Does an urgency cost change the results? Main grid x lateness costs.

Usage:
    python run_lateness.py --smoke   # default delay, reversal cost 10, seeds 0-19
    python run_lateness.py           # 9 cells x lateness 0/1/2/4 x 7 policies x 500 seeds

Every step that ends with the request still valid (ACT or RED) costs
lateness_cost (RewardConfig.lateness_cost; 0 reproduces the original
rewards exactly). The model-based policies (belief_planner, qmdp,
voi_myopic) plan with it. The heuristics do not see it: CommitmentPolicy's
Eq. 2 uses only the reversal and query costs.

Writes results/lateness/ (smoke_ prefix for --smoke):
    episodes.csv  shared episode header + lateness_cost
    summary.csv   per (delay, reversal cost, lateness, policy): reward with 95% CI,
                  correct delivery rate, queries, mean episode steps, mean arrival
                  time of correct ED deliveries, share of episodes that query at
                  the J2->ALT hedge point
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from belief_planner import BeliefPlanner
from commitment_policy import CommitmentPolicy
from policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from run_planner_benchmark import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                   REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy)
from simulator import QUERY, HospitalGraph, RewardConfig, make_scenario, run_episode

OUT = Path(__file__).parent / "results" / "lateness"
LATENESS_COSTS = (0.0, 1.0, 2.0, 4.0)
HEDGE = "J2->ALT(1)"


class QueryPlaces:
    """Records where the wrapped policy sends each query in the current episode."""

    def __init__(self, policy):
        self.policy, self.name, self.places = policy, policy.name, []

    def reset(self):
        self.places = []
        self.policy.reset()

    def act(self, obs, graph):
        action = self.policy.act(obs, graph)
        if action.kind == QUERY:
            self.places.append(str(obs.position))
        return action


def make_policies(delay_probs, rewards):
    planners = [BeliefPlanner(delay_probs, rewards, HORIZON),
                QMDPPolicy(delay_probs, rewards, HORIZON),
                VOIMyopicPolicy(delay_probs, rewards, HORIZON)]
    return planners + [NeverQuery(), PeriodicQuery(3), InfoAgeQuery(3),
                       CommitmentPolicy(rewards, delay_probs, horizon=HORIZON,
                                        info_age_threshold=3)]


def run_cell(profile, cost, lateness, seeds, graph):
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost, lateness_cost=lateness)
    scenarios = {s: make_scenario(s, HORIZON, delay_probs=delay_probs) for s in seeds}
    rows = []
    for policy in make_policies(delay_probs, rewards):
        if hasattr(policy, "setup"):
            policy.setup(graph)
        places = QueryPlaces(policy)
        timed = TimedPolicy(places)
        for seed, scenario in scenarios.items():
            r = run_episode(timed, scenario, graph, rewards)
            rows.append({
                "delay_profile": profile, "reversal_cost": cost, "seed": seed,
                "policy": policy.name, "outcome": r.outcome, "total_reward": r.total_reward,
                "travel_steps": r.travel_steps, "query_count": r.query_count,
                "reversals": r.reversals, "success": int(r.success),
                "incorrect_delivery": int(r.incorrect_delivery),
                "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
                "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
                "lateness_cost": lateness, "hedge_queries": places.places.count(HEDGE),
            })
    return rows


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["delay_profile"], r["reversal_cost"], r["lateness_cost"], r["policy"])
        groups.setdefault(key, []).append(r)
    out = []
    for (profile, cost, lateness, name), sel in groups.items():
        reward = np.array([r["total_reward"] for r in sel], dtype=float)
        se = reward.std(ddof=1) / np.sqrt(len(reward)) if len(reward) > 1 else 0.0
        ed = [r["episode_steps"] for r in sel if r["outcome"] == "delivered_correct_ED"]
        out.append({
            "delay_profile": profile, "reversal_cost": cost, "lateness_cost": lateness,
            "policy": name, "episodes": len(sel), "mean_reward": reward.mean(),
            "reward_ci_low": reward.mean() - 1.96 * se, "reward_ci_high": reward.mean() + 1.96 * se,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "mean_steps": np.mean([r["episode_steps"] for r in sel]),
            "correct_ed_arrival": np.mean(ed) if ed else "",
            "hedge_query_share": np.mean([r["hedge_queries"] > 0 for r in sel]),
        })
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        cells, seeds, prefix = [("default", 10)], SMOKE_SEEDS, "smoke_"
    else:
        cells, seeds, prefix = ([(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS],
                                EVALUATION_SEEDS, "")
    OUT.mkdir(parents=True, exist_ok=True)
    graph, rows = HospitalGraph(), []
    for profile, cost in cells:
        for lateness in LATENESS_COSTS:
            rows += run_cell(profile, cost, lateness, seeds, graph)
            print(f"{profile} rev={cost} late={lateness}: {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["lateness_cost"], r["seed"], r["policy"])
            for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(OUT / f"{prefix}episodes.csv", rows, list(EPISODE_FIELDS) + ["lateness_cost"])
    summary = summarize(rows)
    write_csv(OUT / f"{prefix}summary.csv", summary, list(summary[0]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
