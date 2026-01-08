"""End-to-end entry point for the StudyTime project.

This script is meant to satisfy the course requirement that:
    python main.py
runs end-to-end without errors and reproduces the main artifacts.

It executes three steps:
  1) generate synthetic dataset (JSONL)
  2) train surrogate models
  3) evaluate policies + produce plots

You can override defaults with CLI flags (see --help).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"\n[main] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-topics", type=int, default=3)
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=str, default="data/dataset.jsonl")
    parser.add_argument("--artifacts", type=str, default="artifacts")
    parser.add_argument("--results", type=str, default="results")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_path = root / args.data
    artifacts_dir = root / args.artifacts
    results_dir = root / args.results

    data_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1) dataset
    run([
        sys.executable,
        "-u",
        str(root / "scripts" / "generate_data.py"),
        "--n-topics",
        str(args.n_topics),
        "--budget",
        str(args.budget),
        "--n-samples",
        str(args.n_samples),
        "--out",
        str(data_path),
        "--seed",
        str(args.seed),
    ])

    # 2) training
    run([
        sys.executable,
        "-u",
        str(root / "scripts" / "train_models.py"),
        "--data",
        str(data_path),
        "--out",
        str(artifacts_dir),
        "--seed",
        str(args.seed),
    ])

    # 3) evaluation
    run([
        sys.executable,
        "-u",
        str(root / "scripts" / "evaluate_policies.py"),
        "--n-topics",
        str(args.n_topics),
        "--budget",
        str(args.budget),
        "--n-eval",
        str(args.n_eval),
        "--models",
        str(artifacts_dir),
        "--report",
        str(results_dir / "eval_summary.json"),
        "--fig-dir",
        str(results_dir),
        "--seed",
        str(args.seed),
    ])

    print("\n[main] done.")
    print(f"[main] artifacts: {artifacts_dir}")
    print(f"[main] results:   {results_dir}")


if __name__ == "__main__":
    main()
