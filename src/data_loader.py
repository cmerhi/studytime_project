"""Data loading utilities for the StudyTime project.

The project uses synthetic data generated from the simulator (JSONL format).
This module provides small helpers used by training/evaluation scripts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np


def load_dataset_jsonl(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (X, y) from a JSONL dataset created by scripts/generate_data.py.

    Each line is expected to contain:
      - "x": feature vector (list[float])
      - "y": allocation shares (list[float])
    """
    path = Path(path)
    X, y = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            X.append(obj["x"])
            y.append(obj["y"])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)
