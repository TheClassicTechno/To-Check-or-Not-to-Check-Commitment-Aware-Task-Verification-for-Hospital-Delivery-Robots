"""Standard POMDP baselines for the delivery problem (Juli).

qmdp        Q-values of the fully observed MDP over (t, position, z), weighted
            by the robot's belief. QMDP assumes the status will be known from
            the next step on, so it never sees a reason to pay for a QUERY.
            That is a known property of QMDP, not a bug.
voi_myopic  Myopic value of information. W(t, pos, s, tau, pending) is the
            best value when NO new queries are allowed (a reply already in
            flight still arrives and is used). With no query pending, the
            policy queries iff
                Q(QUERY) = -C_q + E[W after one step, reply arriving at
                           t+1+D]  >  max over non-query actions of Q,
            i.e. iff one query now, followed by acting optimally without
            further queries, beats never querying. Equivalently, the value
            of the reply exceeds the query cost plus the step it takes.
            Otherwise (and while a reply is pending) it acts greedily on W.

Timing and rewards match simulator.py and belief_planner.py: every action
takes one step, terminal arrival is scored with the status at arrival, and
arrival wins over timeout at the horizon.
"""

from functools import lru_cache

import numpy as np

from belief_planner import BeliefPlanner
from request_model import INV, T_Z
from simulator import MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, Action, Position


class QMDPPolicy:
    name = "qmdp"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z):
        # Reuse the planner's model helpers (movement, payoffs, T powers).
        self.model = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.R, self.H, self.T = self.model.R, horizon, self.model.T
        self._v = lru_cache(maxsize=None)(self._v_uncached)

    def setup(self, graph):
        """Build the whole MDP table reachable from the start (all actions are
        explored, so every (t, position, z) the policy can meet is cached)."""
        self.model.graph = graph
        return max(self._v(0, Position(SUPPLY), z) for z in range(3))

    def reset(self):
        pass

    # ---- fully observed MDP over (t, position, z) ---------------------------
    def q_mdp(self, t, pos, z, action):
        """Value of `action` at decision t if z_t = z is known (and every later
        status will be known too)."""
        m, t1 = self.model, t + 1
        # Expected lateness cost: charged when z_{t+1} is still valid.
        r = -self.R.lateness_cost * (1.0 - self.T[z][INV]) if self.R.lateness_cost else 0.0
        if action.kind == MOVE:
            new_pos, rev = m.advance(pos, action.target)
            r -= self.R.move_cost + (self.R.reversal_cost if rev else 0.0)
            if new_pos.at_node and new_pos.u in TERMINAL_NODES:
                return r + float(self.T[z] @ m.payoff[new_pos.u])
        else:  # WAIT or QUERY: stay put; a query buys nothing when z is known
            new_pos = pos
            r -= self.R.wait_cost if action.kind == WAIT else self.R.query_cost
        if t1 >= self.H:
            return r + self.R.timeout
        return r + sum(self.T[z, j] * self._v(t1, new_pos, j) for j in range(3) if self.T[z, j] > 0)

    def _v_uncached(self, t, pos, z):
        return max(self.q_mdp(t, pos, z, a) for a in self.model.legal_actions(pos, None))

    def value(self, t, pos, z):
        return self._v(t, pos, z)

    # ---- policy -------------------------------------------------------------
    def act(self, obs, graph):
        if self.model.graph is None:
            self.setup(graph)
        tp = obs.pending_sample_time if obs.query_pending else None
        b = np.asarray(obs.belief, dtype=float)
        best, best_q = None, -np.inf
        for a in self.model.legal_actions(obs.position, tp):  # same tie order as planner
            q = sum(b[z] * self.q_mdp(obs.t, obs.position, z, a) for z in range(3) if b[z] > 0)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best


class _NoQueryPlanner(BeliefPlanner):
    """Exact planner restricted to MOVE and WAIT: its value is W above."""

    def legal_actions(self, pos, pending):
        return [a for a in super().legal_actions(pos, pending) if a.kind != QUERY]


class VOIMyopicPolicy:
    name = "voi_myopic"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z):
        self.w = _NoQueryPlanner(delay_probs, rewards, horizon, T)

    def setup(self, graph):
        """Builds W only for states reachable WITHOUT queries. States reached
        after a query (new report or pending reply) are filled in lazily
        during act(), so decision_ms includes part of the table building.
        Compare this policy's cost by setup + total decision time."""
        return self.w.setup(graph)

    def reset(self):
        pass

    def query_gain(self, t, pos, s, tau):
        """Q(QUERY) minus the best non-query Q, with no query pending."""
        q_query = self.w.q_value(t, pos, s, tau, None, Action(QUERY))
        return q_query - self.w.value(t, pos, s, tau, None)

    def act(self, obs, graph):
        if self.w.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        if tp is None and self.query_gain(obs.t, obs.position, s, tau) > 1e-9:
            return Action(QUERY)
        best, best_q = None, -np.inf
        for a in self.w.legal_actions(obs.position, tp):
            q = self.w.q_value(obs.t, obs.position, s, tau, tp, a)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best
