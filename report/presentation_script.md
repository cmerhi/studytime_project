# Presentation Script (2–3 minutes)

**Slide 1 — Problem & Goal**
We all juggle many topics with limited time and fading memory. Goal: learn how to split a fixed study-time budget to maximize exam score.

**Slide 2 — Simulator**
Each topic has: initial mastery m0, difficulty, decay (forgetting), and a shape parameter for diminishing returns. We simulate study in discrete slots and compute the final score as the sum of masteries.

**Slide 3 — Oracle & Dataset**
For thousands of random topic settings, a dynamic-programming oracle computes the optimal allocation. We store features (topic parameters + budget) and targets (optimal allocation shares).

**Slide 4 — Models**
We train supervised models (Random Forest, Gradient Boosting, small MLP) to predict allocation shares from parameters. Baselines: uniform, proportional-to-difficulty, greedy marginal gain.

**Slide 5 — Evaluation**
Metric: regret relative to the oracle's score. We also test robustness to misspecified parameters.

**Slide 6 — Results (Placeholder)**
Show plots comparing learned models vs. baselines. Highlight best average regret and where each method wins.

**Slide 7 — Takeaways**
Supervised learning can learn strong allocation policies directly from parameters. Simulator allows fast iteration and ablations.
