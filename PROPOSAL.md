# Project proposal (short)

## Research question
Given topic parameters (initial mastery, difficulty, forgetting rate, diminishing-returns shape) and a fixed time budget split into discrete study slots, **how should a student allocate study time across topics to maximize the final total score**?

## Approach
1. Build an object-oriented simulator for learning + forgetting dynamics.
2. Use a dynamic-programming (DP) planner on a discretized mastery grid as an **approximate oracle**.
3. Generate a synthetic dataset of instances labeled with oracle allocation shares.
4. Train supervised regression models (Random Forest, Gradient Boosting, MLP) to predict oracle shares.
5. Evaluate baseline heuristics vs learned policies by achieved score and an oracle-gap diagnostic.

## Deliverables
- Reproducible codebase (`python main.py` runs the full pipeline).
- Saved artifacts (trained models + JSON reports).
- Figures comparing policies.
- Technical report (PDF) and slide deck.
