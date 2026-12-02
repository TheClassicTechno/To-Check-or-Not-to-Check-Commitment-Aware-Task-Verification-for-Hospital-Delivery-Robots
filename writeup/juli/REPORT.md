# Juli's package: report

Branch `research/juli-planning`, started from `d0ba674`. Covers J1 (theory), J2 (QMDP and
myopic VOI baselines), J3 (scaling study) and J4 (scaling section). Open problems in
shared code are in `ISSUES.md`.

## Environment

- Apple M5, macOS 26.2, one process (no parallelism).
- Python 3.13.7, numpy 2.5.3.
- The figure was drawn in a separate venv (numpy 2.5.5, matplotlib 3.11.2), because the
  system Python has no matplotlib.
- pdflatex was used for compile checks.

## Commands run

```
python -m pytest -q                       # 119 passed, 60 subtests passed (29 s)
python run_pomdp_baselines.py --smoke
python run_pomdp_baselines.py             # 9 cells x 500 seeds x 2 policies
python -m scaling.run --smoke
python -m scaling.run                     # 30 graphs x 200 seeds x 7 policies (~40 min)
python -m scaling.retime                  # re-times planner setup without tracemalloc
python -m scaling.run --summary-only      # rebuilds summary.csv (adds setup_timeouts)
python -m scaling.plot                    # results/scaling/scaling.png (needs matplotlib)
python writeup/juli/query_structure.py    # when querying is optimal (gap G4), ~1 min
```

theory.tex and scaling.tex were compile-checked together through a small wrapper (amsthm
and graphicx), with no warnings.

## Row counts (all keys checked unique)

| File | Rows |
| --- | --- |
| `results/pomdp_baselines/episodes.csv` | 9,000 (2 policies x 9 cells x 500 seeds) |
| `results/scaling/episodes.csv` | 42,000 (3 sizes x 10 graphs x 7 policies x 200 seeds) |
| `results/scaling/graphs.csv` | 30 graphs, all status `ok` (no setup timeouts) |
| `results/scaling/smoke_episodes.csv` | 280 |

## Key numbers

**J1 (theory).** Planner states vs the bound 3·P·(1+Dmax)·H(H+1)/2 on the hospital
graph (P=19). The counts are the same for reversal costs 0, 10 and 20.

| Delay profile | States | Bound |
| --- | --- | --- |
| immediate | 7,810 | 11,970 |
| default | 26,919 | 47,880 |
| fixed_3 | 20,058 | 47,880 |

In every cell, the oldest pending query in the table has age Dmax−1, and every pending
query has τp > τ.

**J2 (baselines), main grid.**
- QMDP scores −21.46 in every cell and makes 0 queries.
- Myopic VOI scores:
  - immediate: 18.57, with 6.01 queries per episode;
  - default: 22.49–24.38, with about 3.4 queries per episode;
  - fixed_3: 14.71, with 2.51 queries per episode.

**J3 (scaling).** Default delay, reversal cost 10.

| Nodes | Positions | States (k) | Setup (s) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| 20 | 60–78 | 113 | 1.4 | 21 |
| 50 | 166–196 | 243 | 3.2 | 46 |
| 100 | 328–382 | 503 | 6.8 | 93 |

- States are 53–62% of the bound. Setup costs a steady 12.5–13.6 µs per state.
- Mean reward at 20 / 50 / 100 nodes:

  | Policy | 20 | 50 | 100 |
  | --- | --- | --- | --- |
  | belief_planner | 29.4 | 25.1 | 26.6 |
  | voi_myopic | 24.5 | 20.6 | 22.3 |
  | commitment_full | 9.9 | −0.6 | 0.4 |
  | periodic_3 | −1.8 | −6.8 | −11.2 |
  | info_age_3 | −0.4 | −9.7 | −9.8 |
  | qmdp | −18.6 | −17.5 | −18.6 |
  | never_query | −20.6 | −25.1 | −22.0 |

- On matched episodes, the planner's lead over VOI is +4.9 / +4.6 / +4.3. The paired
  bootstrap 95% CIs all exclude 0: [3.4, 6.4], [3.1, 6.0], [2.9, 5.8].
- The planner's lead over commitment_full is +19.5 to +26.3.

**When querying is optimal (gap G4, extra; `writeup/juli/query_structure.py`).**
- Setup: route positions × times × report ages, last report "active", nothing
  pending, all 9 cells. That gives 1,071 (position, time) pairs.
- Querying is optimal at some age in 627 of them. In 600 of those (96%) the rule is
  a threshold, a ≥ a*(position, t). 24 of the 27 exceptions are under fixed_3.
- The threshold depends on location. It is low at J2 and J3 (median 1–2) and high or
  never elsewhere. Under immediate replies, SUPPLY is never optimal (unit test).
- In simulation, with immediate or default delays, 83–96% of planner queries are at
  J2 or at J2->ALT(1), a hedge point. None are at SUPPLY.
- In theory.tex, with Table `tab:threshold`.

## Checks beyond the unit tests

- **The exact planner's value matches simulation.** Its V(0) equals the simulated mean
  in all 9 cells. This was done in earlier work; see the planner benchmark.
- **Myopic VOI's no-query value W matches simulation.** W(0) = 2.006. A W-greedy
  policy with query cost 1e6 scores 1.02 ± 5.54 over 500 seeds (z = −0.35), in all 9
  cells, with 0 queries. The cells are identical because, with no queries, the delays
  never matter and the policy never reverses. The default/cost-10 cell is a unit test
  (`test_no_query_value_matches_simulation`).
- **Setup timing is sound.** The state count is unchanged when setup is re-run without
  tracing, on all 30 graphs.

## Deviations from the prompt

1. **QMDP test.** The prompt asked for a test that QMDP's values equal the planner's
   "when the status is fully known". That is false. Even with z known now, the planner
   must plan under future status changes, while QMDP assumes the status will be known
   from the next step on. The test instead checks that QMDP is an upper bound on the
   exact value in every state checked, with equality at t = H−1, plus a hand-computed
   QMDP value.
2. **VOI rule.** VOI is defined as "query iff Q_W(QUERY) > max over other actions of
   Q_W". This is the prompt's "value of the reply exceeds query_cost", with the query
   cost, the step it takes, and the delay distribution all inside Q_W. It is defined in
   the docstring and in theory.tex.
3. **Timeout log.** Setup timeouts are logged in both places: per graph in
   `graphs.csv` (status column) and per size and policy in `summary.csv`
   (`setup_timeouts`). A policy that timed out on every graph of a size still gets a
   summary row, with 0 episodes. None occurred.
4. **Extra columns.** `graphs.csv` also records `*_total_ms`, the setup plus all
   decisions. VOI builds its table lazily inside `act()`, so its setup time alone would
   understate its cost.

## What failed or was fixed along the way

- **Inflated setup times (fixed).** The first full scaling run timed planner setup
  with tracemalloc on. This inflated setup about 10x: 13–68 s instead of 1.4–6.8 s.
  Two graphs (50/2 and 100/1) were further inflated to 171 s and 142 s by CPU
  contention from my own audit commands. Rewards do not depend on timing, so:
  - `scaling/retime.py` re-timed every graph without tracing (the traced time is kept
    as `belief_planner_setup_ms_traced`);
  - `scaling/run.py` now measures memory in a separate, untimed pass.

  The smoke rerun after this change gave identical rewards.
- **Lazy QMDP table (fixed).** QMDP's setup was first lazy, which made its setup time
  look like 0.03 ms. It now builds the full table in setup. The rerun of the main grid
  gave identical rewards.
- **Weak tests (rewritten).** Several first-draft tests were weak:
  - a VOI D=0 test with a vacuous assertion;
  - a shortcut test that did not create a real shortcut.
- **Audit fixes:**
  - `generate_graph` stored the ALT attachment node as `np.str_`; it is now a plain
    `str`;
  - multiple setup timeouts on one graph overwrote each other; they are now appended;
  - the backup cost in theory.tex was corrected to O(|A|).

## Cut or not done

- **File location.** `query_structure.py` and its two CSVs live in `writeup/juli/`,
  because rule 2 limits me to my own paths. Move them at integration if preferred.
- **Figure path for integration (Jolie).** scaling.tex uses
  `results/scaling/scaling.png` relative to the repo root. `paper/main.tex` needs
  `\graphicspath{{../}}` or a `../` prefix.
- **Online and point-based solvers (G3).** No POMCP, DESPOT or SARSOP. The planner is
  exact here, so these would only matter as approximate comparisons at larger scale.
- **Query-structure claims are empirical**, measured on the 7-node graph. There is no
  proof of a threshold, and it does not always hold (27 exceptions).

- **Lateness penalty.** Not added; see ISSUES.md #1. It changes `simulator.py`, so it
  is a team decision.
- **Graph-level confidence intervals.** Scaling CIs resample episodes. They do not
  account for between-graph variation.
- **Heuristic decision times.** The heuristics' decision_ms on large graphs mostly
  measures the simulator's per-step shortest-route recomputation (`simulator.py` is
  read-only). So those times are not used to compare planning cost.
