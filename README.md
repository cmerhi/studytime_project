# StudyTime — Advanced Programming Final Project (Fall 2025)

**Author:** Charbel Merhi — Student ID 19402197  
**Project title:** *StudyTime: Learning to Allocate Study Time with a Simulator and Supervised Surrogates*

## 1) Quick start (recommended)

From the repository root:

```bash
python -m pip install -r requirements.txt
python main.py
```

This will:
1. Generate a synthetic dataset in `data/`
2. Train supervised models and save them in `artifacts/`
3. Evaluate baseline + learned policies and save metrics/figures in `results/`

## 2) Reproducing the exact run used in the report

```bash
# clean outputs
rm -rf artifacts results
mkdir -p artifacts results

# 2000-sample run (3 topics, budget 40)
python -u scripts/generate_data.py --n-topics 3 --budget 40 --n-samples 2000 --out data/dataset.jsonl
python -u scripts/train_models.py --data data/dataset.jsonl --out artifacts/ --seed 0
python -u scripts/evaluate_policies.py --data data/dataset.jsonl --models artifacts/ --report results/eval_summary.json

# check outputs
ls -lh data/dataset.jsonl artifacts results
ls -lh results/*.png
```

## 3) Project structure

```
StudyTime_Submission/
├─ README.md
├─ PROPOSAL.md
├─ environment.yml
├─ requirements.txt
├─ main.py                    # entry point (must run)
├─ src/                       # source code modules
├─ scripts/                   # dataset generation, training, evaluation
├─ data/                      # generated dataset (synthetic)
├─ results/                   # figures + eval_summary.json
├─ report/                    # LaTeX report sources
└─ tests/                     # small unit tests
```

## 4) Notes

- The dataset is **synthetic**, generated from the simulator (no external download).
- Random seeds are fixed in scripts to ensure reproducibility.
