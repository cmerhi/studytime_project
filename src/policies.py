
"""
Heuristic and learned policies interface.
"""
from __future__ import annotations
from typing import List
import numpy as np
from .simulator import Simulator, greedy_policy

def uniform_policy(sim: Simulator, budget: int) -> List[int]:
    n = len(sim.params)
    return [i % n for i in range(budget)]

def proportional_difficulty_policy(sim: Simulator, budget: int) -> List[int]:
    diffs = np.array([tp.difficulty for tp in sim.params], dtype=float)
    probs = diffs / diffs.sum()
    choices = np.random.default_rng(0).choice(len(sim.params), size=budget, p=probs)
    return list(map(int, choices))

def greedy_marginal_policy(sim: Simulator, budget: int) -> List[int]:
    return greedy_policy(sim, budget)
