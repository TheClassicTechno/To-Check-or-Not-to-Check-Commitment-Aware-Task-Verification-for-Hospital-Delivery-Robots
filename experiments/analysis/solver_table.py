"""Paired comparison of the general-purpose POMDP solvers with the exact planner
on the main grid (7-node map). Numbers for the CS238 report's solver table.

Run from the repo root:  python experiments/analysis/solver_table.py
Writes experiments/analysis/solver_table.csv: per (delay, reversal cost, policy) the
mean reward, the paired gap to the exact planner with a 95% percentile
bootstrap CI (2,000 resamples of the 500 seeds, fixed RNG seed, the same
resamples for every comparison, as in run_ablation.py), and seconds per
episode.

Inputs: planner episodes from results/planner/episodes.csv; solvers from
results/{pomcp,sarsop,despot}/episodes.csv. While the DESPOT evaluation is
still running, its rows are read from results/despot/partial_*.jsonl.
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("solver_table.csv")
SEEDS = range(1000, 1500)


def load_csv(path):
    return list(csv.DictReader(open(path))) if path.exists() else []


def load_despot():
    rows = load_csv(ROOT / "results/despot/episodes.csv")
    if rows:
        return rows
    for path in sorted((ROOT / "results/despot").glob("partial_*.jsonl")):
        rows += [json.loads(line) for line in open(path) if line.strip()]
    return rows


def main():
    planner = {(r["delay_profile"], int(r["reversal_cost"]), int(r["seed"])): float(r["total_reward"])
               for r in load_csv(ROOT / "results/planner/episodes.csv")
               if r["policy"] == "belief_planner"}
    rows = (load_csv(ROOT / "results/pomcp/episodes.csv") +
            load_csv(ROOT / "results/sarsop/episodes.csv") + load_despot())
    groups = {}
    for r in rows:
        groups.setdefault((r["delay_profile"], int(r["reversal_cost"]), r["policy"]), {})[
            int(r["seed"])] = r
    draws = np.random.default_rng(20261130).integers(len(SEEDS), size=(2000, len(SEEDS)))
    out = []
    for (profile, cost, name), by_seed in sorted(groups.items()):
        if sorted(by_seed) != list(SEEDS):
            print(f"skip {profile} {cost} {name}: {len(by_seed)} of {len(SEEDS)} seeds")
            continue
        reward = np.array([float(by_seed[s]["total_reward"]) for s in SEEDS])
        diff = reward - np.array([planner[(profile, cost, s)] for s in SEEDS])
        lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
        out.append({"delay_profile": profile, "reversal_cost": cost, "policy": name,
                    "mean_reward": round(reward.mean(), 3), "gap_to_planner": round(diff.mean(), 3),
                    "gap_ci_low": round(lo, 3), "gap_ci_high": round(hi, 3),
                    "seconds_per_episode": round(np.mean([float(by_seed[s]["decision_ms"])
                                                          for s in SEEDS]) / 1000, 3)})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['delay_profile']:9s} {r['reversal_cost']:2d} {r['policy']:22s} "
              f"{r['mean_reward']:7.2f} gap {r['gap_to_planner']:7.2f} "
              f"[{r['gap_ci_low']:.2f}, {r['gap_ci_high']:.2f}] {r['seconds_per_episode']:.2f}s")


if __name__ == "__main__":
    main()
