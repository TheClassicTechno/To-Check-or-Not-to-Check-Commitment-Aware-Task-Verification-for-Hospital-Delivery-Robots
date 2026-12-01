# Issues found (Juli)

These are problems in shared, read-only code or in the shared model. I have written
them up and not fixed them, per the shared rules.

## 1. No lateness penalty for the delivery (model gap, `simulator.py` RewardConfig)

The only cost of delivering late is the per-step move/wait cost of 1, plus the −40
timeout at the horizon. As a result, the exact planner can optimally *stall*.

Example: immediate replies, reversal cost 10, the request stays active throughout. The
planner moves to J2→ALT(1), queries 5 times in place, then goes to ED and delivers at
t=16 (reward 75). It is waiting to see whether the request changes while it sits
near ALT.

This is correct for the current rewards: the planner's exact value matches the
simulated mean in all 9 cells. But a reviewer may object that an emergency delivery
should be urgent.

Suggested team decision: add a lateness cost to RewardConfig, for example a penalty
per step that a valid request remains undelivered, or a delivery reward that decays
with time. Then re-run every policy. This changes `simulator.py`, so it must be done
by the whole team at integration, not by one package.

## 2. Myopic VOI procrastinates when replies are immediate (expected behavior, reported)

`voi_myopic` compares "query once now, then never again" against "never query". With
immediate replies, this rule says to query at every step: right after a reply the
robot is certain, and one step later it is uncertain again. In an always-active
request it queried 16 times at SUPPLY, then rushed to ALT and delivered to the wrong
destination.

Over the immediate-delay cells it queries 6.0 times per episode and scores 18.6, below
its 22.5-24.4 under the default delays. It never once delivers correctly to ED (0 of 500
episodes).

This is a known weakness of myopic value of information, because it ignores the option
to query later. The code matches its definition (see the tests). Report it as a finding
about the baseline, not as a bug.
