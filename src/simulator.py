"""
Simulator for study-time allocation with learning and forgetting.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np

@dataclass
class TopicParams:
    m0: float            # initial mastery in [0, 1]
    difficulty: float    # >0, higher means harder/slower learning
    decay: float         # forgetting rate per idle slot in [0, 1]
    shape: float         # controls diminishing returns (>=1)

class Simulator:
    """
    Discrete-time simulator.
    - time is split into integer slots (e.g., 5 minutes)
    - each slot, you can allocate to exactly one topic
    - mastery evolves with a simple saturating learning function
    - idle topics decay
    """
    def __init__(self, topic_params: List[TopicParams], noise: float = 0.0, seed: int = 123):
        self.params = topic_params
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def step(self, mastery: np.ndarray, action: int) -> np.ndarray:
        """Advance one time slot. `action` is the topic index to study this slot."""
        p = self.params
        new_m = mastery.copy()
        # decay all topics
        for i, tp in enumerate(p):
            if i != action:
                new_m[i] = max(0.0, new_m[i] * (1 - tp.decay))
        # learn on selected topic
        tp = p[action]
        # diminishing returns via shape: larger shape -> more diminishing
        learn_rate = 1.0 / (tp.difficulty * tp.shape)
        gain = learn_rate * (1 - new_m[action])**(1 / tp.shape)
        if self.noise > 0:
            gain += self.rng.normal(0, self.noise)
        new_m[action] = float(np.clip(new_m[action] + max(0.0, gain), 0.0, 1.0))
        return new_m

    def rollout(self, allocation: List[int], seed: int | None = None) -> float:
        """Run a full allocation plan (sequence of topic indices). Return total score (sum mastery)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mastery = np.array([tp.m0 for tp in self.params], dtype=float)
        for a in allocation:
            mastery = self.step(mastery, a)
        # exam score: sum of mastery across topics
        return float(np.sum(mastery))

def greedy_policy(sim: Simulator, budget: int) -> List[int]:
    """Myopic policy: at each step, choose the topic with highest marginal gain."""
    alloc = []
    mastery = np.array([tp.m0 for tp in sim.params], dtype=float)
    for _ in range(budget):
        best_gain, best_i = -1.0, 0
        for i, tp in enumerate(sim.params):
            # simulate one-step gain
            pre = mastery.copy()
            post = sim.step(pre, i)
            gain = float(np.sum(post) - np.sum(pre))
            if gain > best_gain:
                best_gain, best_i = gain, i
        alloc.append(best_i)
        mastery = sim.step(mastery, best_i)
    return alloc
