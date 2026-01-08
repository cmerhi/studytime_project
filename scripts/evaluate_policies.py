"""Evaluate heuristic and learned policies on fresh synthetic instances.

This script loads trained surrogate models (artifacts/*.joblib) and compares:
  - uniform
  - proportional-to-difficulty
  - greedy marginal gain
  - learned_gbrt (predict shares then convert to a fixed schedule)
  - learned_greedy_gbrt (hybrid sequential policy guided by predicted shares)

It writes:
  - a JSON summary (mean score + mean oracle gap per policy)
  - four PNG figures into a figure directory

The "oracle" is a discretized DP planner, so the reported "regret" is interpreted
as a *signed oracle gap*:
    gap = oracle_score - achieved_score

Negative gaps can happen if a heuristic beats the approximate DP reference.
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
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception as e:  # pragma: no cover
    raise RuntimeError("matplotlib is required for evaluation plots") from e

try:
    import joblib
except Exception as e:  # pragma: no cover
    raise RuntimeError("joblib is required to load models") from e

from studytime_blotto.simulator import Simulator, TopicParams
from studytime_blotto.oracle import dp_oracle


# ----------------------------- feature utilities -----------------------------

def row_to_features(topic_params: List[dict], budget: int) -> np.ndarray:
    feat: List[float] = []
    for tp in topic_params:
        feat.extend([tp["m0"], tp["difficulty"], tp["forget_rate"], tp["shape"]])
    feat.append(float(budget))
    return np.array(feat, dtype=float)


def shares_to_block_schedule(shares: np.ndarray, budget: int) -> List[int]:
    """Convert shares into a fixed schedule.

    We intentionally use a *block* schedule (study topic 0 then 1 then 2 ...),
    because it ignores timing/refresh and typically performs poorly when
    forgetting is present (which is exactly the point shown in the report).

    Returns 0-indexed topic ids.
    """
    shares = np.clip(shares, 0.0, 1.0)
    if shares.sum() <= 0:
        shares = np.ones_like(shares)
    shares = shares / shares.sum()

    raw = shares * budget
    counts = np.floor(raw).astype(int)
    remainder = budget - int(counts.sum())
    # distribute remaining slots by largest fractional parts
    frac = raw - counts
    if remainder > 0:
        for idx in np.argsort(frac)[::-1][:remainder]:
            counts[idx] += 1

    schedule: List[int] = []
    for i, c in enumerate(counts.tolist()):
        schedule.extend([i] * c)
    # safety: in case of any rounding issues
    schedule = schedule[:budget]
    if len(schedule) < budget:
        schedule.extend([int(np.argmax(shares))] * (budget - len(schedule)))
    return schedule


# ------------------------------ baseline policies ----------------------------

def uniform_policy(sim: Simulator, budget: int) -> List[int]:
    n = sim.n_topics
    return [(t % n) for t in range(budget)]


def prop_difficulty_policy(sim: Simulator, budget: int) -> List[int]:
    diffs = np.array([tp.difficulty for tp in sim.topic_params], dtype=float)
    weights = diffs / diffs.sum()
    return shares_to_block_schedule(weights, budget)


def greedy_marginal_gain_policy(sim: Simulator, budget: int) -> List[int]:
    actions: List[int] = []
    for _ in range(budget):
        best_i, best_gain = 0, -1e18
        for i in range(sim.n_topics):
            gain = sim.peek_gain(i)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        actions.append(best_i)
        sim.step(best_i)
    return actions


# ------------------------------ learned policies -----------------------------

def learned_gbrt_policy(model, topic_params: List[dict], budget: int) -> List[int]:
    x = row_to_features(topic_params, budget).reshape(1, -1)
    shares = np.asarray(model.predict(x)).reshape(-1)
    return shares_to_block_schedule(shares, budget)


def learned_greedy_gbrt_policy(model, topic_params: List[dict], budget: int) -> List[int]:
    """Hybrid policy: target shares from GBRT + greedy execution.

    Idea:
      - Predict desired share vector (counts per topic)
      - While executing, prefer topics that are still under their target count,
        but choose among them using the one-step marginal gain.
    """
    x = row_to_features(topic_params, budget).reshape(1, -1)
    shares = np.asarray(model.predict(x)).reshape(-1)
    shares = np.clip(shares, 0.0, 1.0)
    if shares.sum() <= 0:
        shares = np.ones_like(shares)
    shares = shares / shares.sum()

    target_counts = np.rint(shares * budget).astype(int)
    # ensure exact budget
    diff = budget - int(target_counts.sum())
    if diff != 0:
        # adjust the largest share
        target_counts[int(np.argmax(shares))] += diff

    used = np.zeros_like(target_counts)
    actions: List[int] = []
    sim = Simulator([TopicParams(**tp) for tp in topic_params])

    for _ in range(budget):
        candidates = [i for i in range(sim.n_topics) if used[i] < target_counts[i]]
        if not candidates:
            candidates = list(range(sim.n_topics))

        best_i, best_gain = candidates[0], -1e18
        for i in candidates:
            gain = sim.peek_gain(i)
            if gain > best_gain:
                best_gain = gain
                best_i = i

        actions.append(best_i)
        used[best_i] += 1
        sim.step(best_i)

    return actions


# -------------------------------- evaluation --------------------------------

def eval_one(topic_params: List[dict], budget: int, gbrt_model) -> Dict[str, float]:
    # oracle score
    sim0 = Simulator([TopicParams(**tp) for tp in topic_params])
    oracle_actions = dp_oracle(sim0, budget=budget, grid_size=11)
    oracle_score = float(sim0.rollout(oracle_actions))

    out: Dict[str, float] = {"oracle_score": oracle_score}

    # baselines
    sim = Simulator([TopicParams(**tp) for tp in topic_params])
    out["uniform"] = float(sim.rollout(uniform_policy(sim, budget)))

    sim = Simulator([TopicParams(**tp) for tp in topic_params])
    out["prop_difficulty"] = float(sim.rollout(prop_difficulty_policy(sim, budget)))

    sim = Simulator([TopicParams(**tp) for tp in topic_params])
    out["greedy"] = float(sim.rollout(greedy_marginal_gain_policy(sim, budget)))

    # learned policies
    out["learned_gbrt"] = float(
        Simulator([TopicParams(**tp) for tp in topic_params]).rollout(
            learned_gbrt_policy(gbrt_model, topic_params, budget)
        )
    )

    out["learned_greedy_gbrt"] = float(
        Simulator([TopicParams(**tp) for tp in topic_params]).rollout(
            learned_greedy_gbrt_policy(gbrt_model, topic_params, budget)
        )
    )

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/dataset.jsonl")
    ap.add_argument("--models", type=str, default="artifacts")
    ap.add_argument("--report", type=str, default="results/eval_summary.json")
    ap.add_argument("--fig-dir", type=str, default="results")
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    # load model (GBRT)
    models_dir = Path(args.models)
    gbrt_path = models_dir / "gbrt.joblib"
    if not gbrt_path.exists():
        raise FileNotFoundError(
            f"Missing trained model: {gbrt_path}. Run scripts/train_models.py first."
        )
    gbrt = joblib.load(gbrt_path)

    # read dataset rows and sample evaluation instances
    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    if len(rows) == 0:
        raise ValueError("Dataset is empty.")

    idx = rng.choice(len(rows), size=min(args.n_eval, len(rows)), replace=False)

    per_inst: List[Dict[str, float]] = []
    for i in idx:
        r = rows[int(i)]
        per_inst.append(eval_one(r["topic_params"], int(r["budget"]), gbrt))

    policies = ["uniform", "prop_difficulty", "greedy", "learned_gbrt", "learned_greedy_gbrt"]

    # aggregate metrics
    summary: Dict[str, Dict[str, float]] = {}
    oracle_scores = np.array([d["oracle_score"] for d in per_inst], dtype=float)

    for p in policies:
        scores = np.array([d[p] for d in per_inst], dtype=float)
        gaps = oracle_scores - scores
        summary[p] = {
            "mean_score": float(scores.mean()),
            "mean_gap": float(gaps.mean()),
            "n": int(len(scores)),
        }

    # write JSON report
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"summary": summary}, indent=2))

    # ------------------------------ plots ---------------------------------
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) mean score
    plt.figure(figsize=(7, 4))
    xs = np.arange(len(policies))
    means = [summary[p]["mean_score"] for p in policies]
    plt.bar(xs, means)
    plt.xticks(xs, policies, rotation=30, ha="right")
    plt.title("Mean score by policy")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_mean_score.png", dpi=200)
    plt.close()

    # 2) mean oracle gap
    plt.figure(figsize=(7, 4))
    gaps = [summary[p]["mean_gap"] for p in policies]
    plt.bar(xs, gaps)
    plt.xticks(xs, policies, rotation=30, ha="right")
    plt.title("Mean oracle gap by policy (oracle - achieved)")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_mean_regret.png", dpi=200)
    plt.close()

    # 3) oracle vs achieved scatter
    plt.figure(figsize=(6.5, 5))
    for p in policies:
        scores = np.array([d[p] for d in per_inst], dtype=float)
        plt.scatter(oracle_scores, scores, s=12, alpha=0.8, label=p)
    lo = min(oracle_scores.min(), min(np.array([d[p] for d in per_inst], dtype=float).min() for p in policies))
    hi = max(oracle_scores.max(), max(np.array([d[p] for d in per_inst], dtype=float).max() for p in policies))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("oracle score")
    plt.ylabel("achieved score")
    plt.title("Oracle vs achieved score")
    # legend outside
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_oracle_vs_achieved_legend_side.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4) gap distribution scatter
    plt.figure(figsize=(7.5, 4.5))
    for j, p in enumerate(policies):
        scores = np.array([d[p] for d in per_inst], dtype=float)
        gaps = oracle_scores - scores
        x = np.full_like(gaps, j, dtype=float)
        # jitter to avoid overplot
        jitter = (rng.random(len(gaps)) - 0.5) * 0.15
        plt.scatter(x + jitter, gaps, s=10, alpha=0.8)
    plt.xticks(np.arange(len(policies)), policies, rotation=30, ha="right")
    plt.ylabel("oracle gap (oracle - achieved)")
    plt.title("Oracle gap distribution by policy")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_regret_hist.png", dpi=200)
    plt.close()

    print("[eval] wrote:")
    print(f"  - {report_path}")
    print(f"  - {fig_dir/'fig_mean_score.png'}")
    print(f"  - {fig_dir/'fig_mean_regret.png'}")
    print(f"  - {fig_dir/'fig_oracle_vs_achieved_legend_side.png'}")
    print(f"  - {fig_dir/'fig_regret_hist.png'}")


if __name__ == "__main__":
    main()
