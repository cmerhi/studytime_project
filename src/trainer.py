
"""
Training utilities for supervised learning to predict optimal allocations.
"""
from __future__ import annotations
from typing import Dict, Any, Tuple
import json
import numpy as np

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neural_network import MLPRegressor
except Exception:
    # Environment might not have sklearn available at runtime.
    RandomForestRegressor = GradientBoostingRegressor = MLPRegressor = None  # type: ignore

def prepare_xy(sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    params = sample["params"]  # list of dicts per topic
    budget = sample["budget"]
    x = []
    for p in params:
        x.extend([p["m0"], p["difficulty"], p["decay"], p["shape"]])
    x.append(budget)
    y = np.array(sample["optimal_shares"], dtype=float)
    return np.array(x, dtype=float), y

def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    with open(path, "r") as f:
        for line in f:
            s = json.loads(line)
            x, y = prepare_xy(s)
            X.append(x); Y.append(y)
    return np.vstack(X), np.vstack(Y)

def build_models(random_state: int = 0):
    if RandomForestRegressor is None:
        raise RuntimeError("scikit-learn not available in this environment")
    models = {
        "rf": RandomForestRegressor(n_estimators=300, random_state=random_state),
        "gbrt": MultiOutputRegressor(GradientBoostingRegressor(random_state=random_state)),
        "mlp": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=random_state, early_stopping=True),
    }
    return models
