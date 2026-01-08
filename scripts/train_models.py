"""Train supervised surrogate models to predict oracle allocation shares.

This script:
  1) Loads a JSONL dataset produced by scripts/generate_data.py
  2) Builds train/test arrays (features -> share vector)
  3) Trains multiple models
  4) Saves fitted models + a small JSON report

The goal is to keep the pipeline reproducible and easy to run:
    python -u scripts/train_models.py --data data/dataset.jsonl --out artifacts/

"""

from __future__ annotations

import os
import sys

# Allow running this script from the scripts/ folder without installing the package
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

from studytime_blotto.trainer import load_dataset, prepare_xy, build_models


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to dataset.jsonl")
    p.add_argument("--out", required=True, help="Output directory for trained models")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.data)
    Xtr, Xte, Ytr, Yte = prepare_xy(dataset, test_size=0.2, random_state=args.seed)

    models = build_models(random_state=args.seed)

    report = {"seed": args.seed, "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]), "models": {}}

    for name, model in models.items():
        model.fit(Xtr, Ytr)
        pred = model.predict(Xte)
        mae = float(np.mean(np.abs(pred - Yte)))

        joblib_path = out_dir / f"{name}.joblib"
        joblib.dump(model, joblib_path)

        report["models"][name] = {
            "mae": mae,
            "joblib": str(joblib_path),
        }
        print(f"[train] {name} ... saved -> {joblib_path} | mae={mae:.4f}")

    report_path = out_dir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[train] done. Wrote: {report_path}")


if __name__ == "__main__":
    main()
