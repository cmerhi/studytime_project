
"""
Oracle for computing (near-)optimal allocations via brute force or dynamic programming.
"""
from __future__ import annotations
from typing import List, Tuple
import itertools
import numpy as np
from .simulator import Simulator

def brute_force_oracle(sim: Simulator, budget: int, n_topics: int) -> List[int]:
    """
    Brute force over all allocations of length `budget` where each action in {0..n_topics-1}.
    Only feasible for tiny budgets; use for sanity checks.
    """
    best_score = -1.0
    best_alloc: List[int] = []
    for alloc in itertools.product(range(n_topics), repeat=budget):
        score = sim.rollout(list(alloc))
        if score > best_score:
            best_score = score
            best_alloc = list(alloc)
    return best_alloc

def dp_oracle(sim: Simulator, budget: int) -> List[int]:
    """
    Dynamic programming with memoization over (t, mastery rounded bins).
    Approximate but much faster than brute force for moderate budgets.
    """
    from functools import lru_cache
    n = len(sim.params)
    bins = 11  # discretize mastery to 0.0,0.1,...1.0

    def round_state(m):
        return tuple(int(np.clip(np.round(x*10), 0, 10)) for x in m)

    @lru_cache(None)
    def best(t: int, state: tuple) -> Tuple[float, tuple]:
        if t == 0:
            return float(sum(s/10 for s in state)), ()
        # reconstruct mastery vector from bins
        mastery = np.array([s/10 for s in state], dtype=float)
        best_score, best_action, best_next = -1.0, 0, ()
        for a in range(n):
            # one step
            from .simulator import Simulator as SimClass
            # We need a temporary simulator step with same params but deterministic/noiseless
            tmp = SimClass(sim.params, noise=0.0, seed=0)
            post = tmp.step(mastery, a)
            score, next_actions = best(t-1, round_state(post))
            if score > best_score:
                best_score, best_action, best_next = score, a, next_actions
        return best_score, (best_action,) + best_next

    # start state
    start = tuple(int(np.clip(np.round(tp.m0*10), 0, 10)) for tp in sim.params)
    _, actions = best(budget, start)
    return list(actions)
