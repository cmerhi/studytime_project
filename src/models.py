"""Model definitions for the StudyTime project.

Kept minimal on purpose: the main training logic is in scripts/train_models.py.
This module exists mainly to match the course repository structure suggestion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor


@dataclass
class ModelBundle:
    rf: RandomForestRegressor
    gbrt: MultiOutputRegressor
    mlp: MLPRegressor


def make_models(random_state: int = 0) -> Dict[str, object]:
    """Create the 3 regressors used in the report."""
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=random_state,
        n_jobs=-1,
    )
    gbrt = MultiOutputRegressor(
        GradientBoostingRegressor(random_state=random_state)
    )
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 128),
        max_iter=2000,
        random_state=random_state,
    )
    return {"rf": rf, "gbrt": gbrt, "mlp": mlp}
