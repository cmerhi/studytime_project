# Data

This project uses **synthetic** data generated from the simulator.

To generate a dataset (JSONL):
```bash
python -u scripts/generate_data.py --n-topics 3 --budget 40 --n-samples 2000 --out data/dataset.jsonl
```

No external data download is required.
