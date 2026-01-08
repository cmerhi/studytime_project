import os
import sys

# Allow running this script from the scripts/ folder without installing the package
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

#!/usr/bin/env python
import argparse, json, os, random
from typing import List, Dict
from studytime_blotto import Simulator, TopicParams
from studytime_blotto.oracle import dp_oracle
from studytime_blotto.evaluation import shares_from_allocation

def sample_params(n_topics: int, rng) -> List[TopicParams]:
    params = []
    for _ in range(n_topics):
        m0 = rng.uniform(0.0, 0.4)
        difficulty = rng.uniform(0.8, 2.0)
        decay = rng.uniform(0.00, 0.08)
        shape = rng.uniform(1.0, 2.5)
        params.append(TopicParams(m0, difficulty, decay, shape))
    return params

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-topics", type=int, default=4)
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="data/dataset.jsonl")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.seed)

    with open(args.out, "w") as f:
        for i in range(args.n_samples):
            params = sample_params(args.n_topics, rng)
            sim = Simulator(params, noise=0.0, seed=i)
            alloc = dp_oracle(sim, budget=args.budget)
            # store shares rather than sequence (for supervised regression target)
            shares = shares_from_allocation(alloc, args.n_topics)
            rec = {
                "params": [p.__dict__ for p in params],
                "budget": args.budget,
                "optimal_allocation": alloc,
                "optimal_shares": shares,
                "oracle_score": sim.rollout(alloc)
            }
            f.write(json.dumps(rec) + "\n")

if __name__ == "__main__":
    main()
