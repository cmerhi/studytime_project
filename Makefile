.PHONY: test lint data train eval paper

VENV?=.venv
PY?=python

setup:
	$(PY) -m pip install -r requirements.txt

test:
	pytest -q

data:
	$(PY) scripts/generate_data.py --n-topics 4 --budget 80 --n-samples 2000 --out data/dataset.jsonl

train:
	$(PY) scripts/train_models.py --data data/dataset.jsonl --out artifacts/

eval:
	$(PY) scripts/evaluate_policies.py --data data/dataset.jsonl --models artifacts/ --report artifacts/report.json

paper:
	cd report && latexmk -pdf main.tex
