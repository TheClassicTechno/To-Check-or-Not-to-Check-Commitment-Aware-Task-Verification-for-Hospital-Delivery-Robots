"""POMCP (Silver and Veness, 2010) for the delivery problem: an online,
general-purpose POMDP solver to compare with the exact planner.

At every decision the policy runs `n_sims` simulations from the current
history. Each one samples a hidden state from the root belief, descends a
search tree over (action, observation) histories with UCB1, expands one new
node, and finishes with a rollout policy. It then takes the action with the
highest mean return. The horizon is finite and returns are undiscounted, as
in the simulator.

Hidden state: the status z_t and, if a reply is in flight, (reported status
j, arrival time). Observation after each step: the arriving reply's status,
or None. Known: t and the robot's position.

Root belief. Standard POMCP keeps a particle filter. Here the exact belief
is available (writeup/juli/theory.tex, Lemma 1), so each simulation samples
the root state exactly: with last report (s, tau) and a reply sampled at tp
still pending,
    j ~ e_s T^(tp - tau),   z_t | j ~ e_j T^(t - tp),
    D ~ p_D conditioned on D >= t - tp + 1 (not arrived yet).
This removes particle deprivation, so any gap to the exact planner comes
from the tree search, not the belief.

Rollout policies:
    "random"  uniform over legal actions (the POMCP default);
    "to_ed"   move along a shortest route to ED, never query (domain knowledge,
              like the "preferred actions" in the original paper).
"""

import random
from functools import lru_cache
from math import log, sqrt

import numpy as np

from belief_planner import BeliefPlanner
from request_model import INV, T_Z
from simulator import ED, MOVE, QUERY, TERMINAL_NODES, WAIT, Action

ROLLOUTS = ("random", "to_ed")


class _Node:
    __slots__ = ("n", "children")

    def __init__(self):
        self.n = 0
        self.children = {}  # action -> _ActionNode


class _ActionNode:
    __slots__ = ("n", "value", "children")

    def __init__(self):
        self.n, self.value = 0, 0.0
        self.children = {}  # observation -> _Node


def _draw(cum, u):
    """Index of the first cumulative probability >= u."""
    for i, c in enumerate(cum):
        if u <= c:
            return i
    return len(cum) - 1


class POMCPPolicy:
    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z, *, n_sims=1000,
                 c=100.0, rollout="to_ed", seed=0):
        if rollout not in ROLLOUTS:
            raise ValueError(f"rollout must be one of {ROLLOUTS}")
        # The planner object supplies movement, payoffs and T powers; its value
        # table is never built.
        self.m = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.R, self.H = self.m.R, horizon
        self.n_sims, self.c, self.rollout = n_sims, c, rollout
        self.name = f"pomcp_{rollout}_{n_sims}"
        self.seed = seed
        self.rng = random.Random(seed)
        self.T_cum = [np.cumsum(row) for row in self.m.T]
        delays = sorted(self.m.delay)
        self.delays = delays
        self.delay_p = [self.m.delay[d] for d in delays]
        self.delay_cum = np.cumsum(self.delay_p)
        self.graph = None

    # ---- setup ---------------------------------------------------------------
    def setup(self, graph):
        self.graph = self.m.graph = graph
        self._advance = lru_cache(maxsize=None)(self.m.advance)
        self._next_hop = lru_cache(maxsize=None)(self._next_hop_uncached)
        return None

    def reset(self):
        pass  # the tree is rebuilt at every decision; the RNG keeps running

    def _next_hop_uncached(self, pos):
        """MOVE target that reaches ED soonest without stopping at another
        terminal (ties: first in graph order)."""
        def steps_left(target):
            new = self._advance(pos, target)[0]
            if new.at_node and new.u in TERMINAL_NODES:
                return 0 if new.u == ED else float("inf")
            return self.graph.time_to(new, ED)
        targets = self.graph.neighbors(pos.u) if pos.at_node else sorted((pos.u, pos.v))
        return min(targets, key=steps_left)

    # ---- model ---------------------------------------------------------------
    def sample_root(self, t, s, tau, tp):
        """Exact sample of (z_t, pending) given the observable history."""
        rng = self.rng
        if tp is None:
            return _draw(np.cumsum(self.m.belief(s, tau, t)), rng.random()), None
        j = _draw(np.cumsum(self.m.belief(s, tau, tp)), rng.random())
        z = _draw(np.cumsum(self.m.belief(j, tp, t)), rng.random())
        k = t - tp + 1  # the reply has not arrived, so D >= k
        ds = [(d, p) for d, p in zip(self.delays, self.delay_p) if d >= k]
        total = sum(p for _, p in ds)
        u, acc, d = rng.random() * total, 0.0, ds[-1][0]
        for dd, p in ds:
            acc += p
            if u <= acc:
                d = dd
                break
        return z, (j, tp + d)

    def step(self, t, pos, z, pend, action):
        """One simulator step. Returns (pos', z', pend', obs, reward, done)."""
        R, rng = self.R, self.rng
        if action.kind == MOVE:
            pos1, rev = self._advance(pos, action.target)
            r = -R.move_cost - (R.reversal_cost if rev else 0.0)
        elif action.kind == WAIT:
            pos1, r = pos, -R.wait_cost
        else:
            pos1, r = pos, -R.query_cost
        t1 = t + 1
        z1 = _draw(self.T_cum[z], rng.random())
        if R.lateness_cost and z1 != INV:
            r -= R.lateness_cost
        if action.kind == QUERY:
            d = self.delays[_draw(self.delay_cum, rng.random())]
            pend = (z1, t1 + d)
        obs = None
        if pend is not None and pend[1] == t1:
            obs, pend = pend[0], None
        if action.kind == MOVE and pos1.at_node and pos1.u in TERMINAL_NODES:
            return pos1, z1, pend, obs, r + self.m.payoff[pos1.u][z1], True
        if t1 >= self.H:
            return pos1, z1, pend, obs, r + R.timeout, True
        return pos1, z1, pend, obs, r, False

    def legal(self, pos, pend):
        return self.m.legal_actions(pos, pend)

    def rollout_action(self, pos, pend):
        if self.rollout == "random":
            acts = self.legal(pos, pend)
            return acts[self.rng.randrange(len(acts))]
        return Action(MOVE, self._next_hop(pos))

    # ---- search --------------------------------------------------------------
    def _rollout(self, t, pos, z, pend):
        total = 0.0
        while True:
            pos, z, pend, _, r, done = self.step(t, pos, z, pend, self.rollout_action(pos, pend))
            total += r
            t += 1
            if done:
                return total

    def _simulate(self, node, t, pos, z, pend):
        acts = self.legal(pos, pend)
        untried = [a for a in acts if a not in node.children]
        if untried:
            a = untried[0]
            child = node.children[a] = _ActionNode()
            pos1, z1, pend1, obs, r, done = self.step(t, pos, z, pend, a)
            ret = r if done else r + self._rollout(t + 1, pos1, z1, pend1)
            if not done:
                child.children.setdefault(obs, _Node())
        else:
            logn = log(node.n)
            a = max(acts, key=lambda x: node.children[x].value +
                    self.c * sqrt(logn / node.children[x].n))
            child = node.children[a]
            pos1, z1, pend1, obs, r, done = self.step(t, pos, z, pend, a)
            if done:
                ret = r
            else:
                nxt = child.children.get(obs)
                if nxt is None:
                    nxt = child.children[obs] = _Node()
                    ret = r + self._rollout(t + 1, pos1, z1, pend1)
                    nxt.n += 1
                else:
                    ret = r + self._simulate(nxt, t + 1, pos1, z1, pend1)
        node.n += 1
        child.n += 1
        child.value += (ret - child.value) / child.n
        return ret

    def search(self, t, pos, s, tau, tp):
        """Run the simulations and return the root node."""
        root = _Node()
        for _ in range(self.n_sims):
            z, pend = self.sample_root(t, s, tau, tp)
            self._simulate(root, t, pos, z, pend)
        return root

    def act(self, obs, graph):
        if self.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        root = self.search(obs.t, obs.position, s, tau, tp)
        acts = self.legal(obs.position, tp)
        return max(acts, key=lambda a: root.children[a].value if a in root.children
                   else -float("inf"))
