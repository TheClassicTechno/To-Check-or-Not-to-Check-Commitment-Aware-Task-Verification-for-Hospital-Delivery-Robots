#!/usr/bin/env bash
# Reproduce every result in the repo: tests, then smoke runs (seeds 0-19), then
# full runs (seeds 1000-1499). Stops at the first error.
#
#   bash reproduce_all.sh          # tests + smoke + full
#   bash reproduce_all.sh smoke    # tests + smoke only
#   PYTHON=~/.venvs/cs238/bin/python bash reproduce_all.sh
#   SARSOP_BIN=PATH/pomdpsol bash reproduce_all.sh   # also run SARSOP (skipped otherwise)
#
# The full DESPOT and POMCP runs take hours; both resume if interrupted.
#
# Full runs rewrite the committed CSVs in results/. Rewards and outcomes are
# deterministic by seed, so `git diff results/` should only show decision_ms
# (and the figures/summaries that include it). Timing depends on the machine.
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python}"
SARSOP_BIN="${SARSOP_BIN:-}"
MODE="${1:-all}"
step() { printf '\n==> %s\n' "$*"; }

step "Environment"
"$PY" --version
"$PY" -c "import numpy, matplotlib, pytest; print('numpy', numpy.__version__, '| matplotlib', matplotlib.__version__, '| pytest', pytest.__version__)"

step "Tests"
"$PY" -m pytest -q

step "Smoke runs (seeds 0-19)"
"$PY" demo.py > /dev/null
"$PY" run_ablation.py --smoke
"$PY" run_baseline_sweep.py --smoke
"$PY" run_planner_benchmark.py --smoke
"$PY" run_timing.py --smoke
"$PY" run_pomdp_baselines.py --smoke
"$PY" run_ablation_v2.py --smoke
"$PY" run_sensitivity.py --smoke
"$PY" run_pomcp.py --smoke
"$PY" run_despot.py --smoke
"$PY" run_lateness.py --smoke
"$PY" -m scaling.run --smoke
if [[ -n "$SARSOP_BIN" ]]; then "$PY" run_sarsop.py --sarsop-bin "$SARSOP_BIN" --smoke; fi

if [[ "$MODE" == "smoke" ]]; then
    step "Smoke runs finished"
    exit 0
fi

step "Full runs (seeds 1000-1499)"
# Timing first, so its row-for-row check compares against the committed CSVs
# before the runs below rewrite them.
"$PY" run_timing.py
"$PY" pilot.py
"$PY" plot_graph.py
"$PY" run_ablation.py
"$PY" run_baseline_sweep.py
"$PY" run_planner_benchmark.py --ablation-csv results/ablation/episodes.csv
"$PY" run_pomdp_baselines.py
"$PY" run_ablation_v2.py
"$PY" run_sensitivity.py
"$PY" run_pomcp.py
"$PY" run_despot.py
"$PY" run_lateness.py
"$PY" -m scaling.run
if [[ -n "$SARSOP_BIN" ]]; then "$PY" run_sarsop.py --sarsop-bin "$SARSOP_BIN"; fi

step "Paired comparison"
"$PY" combine_experiment_results.py \
    --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv
"$PY" combine_experiment_results.py \
    --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv \
    --extra-csv results/ablation_v2/episodes.csv \
    --extra-csv results/ablation_v2/no_fallback/episodes.csv@_no_fallback \
    --extra-csv results/pomdp_baselines/episodes.csv \
    --extra-csv results/pomcp/episodes.csv \
    --extra-csv results/sarsop/episodes.csv \
    --out results/combined

step "All runs finished"
