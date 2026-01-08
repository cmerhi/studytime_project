
"""
Evaluation helpers.
"""
from __future__ import annotations
from typing import Dict, Any
import numpy as np

def regret(oracle_score: float, achieved_score: float) -> float:
    return float(oracle_score - achieved_score)

def shares_from_allocation(allocation, n_topics):
    counts = np.zeros(n_topics, dtype=float)
    for a in allocation:
        counts[a] += 1
    return (counts / len(allocation)).tolist()
