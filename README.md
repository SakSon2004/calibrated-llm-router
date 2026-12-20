# Calibrated LLM Router & Cost-Quality Cascade

Production-grade LLM routing and cost-quality cascade system built on RouterBench.

## Quickstart (Day 1)

```powershell
# Create Python 3.12 virtual environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -e .

# Download RouterBench 0-shot dataset and print EDA summary
.venv/Scripts/python.exe src/ml/data_loader.py
```

## Project Structure

- `data/raw/` — Raw downloaded datasets (gitignored)
- `data/processed/` — Processed datasets (gitignored)
- `src/ml/` — Data loading (and future ML / calibration modules)
- `src/api/` — Future API service package
- `ui/` — Future Streamlit dashboard
- `notebooks/` — Exploratory notebooks
- `tests/` — Test suite

## Sections (TBD)

- **Architecture** — Coming soon.
- **Data & EDA** — Coming soon.
- **Modeling & Calibration** — Coming soon.
- **API & Cascade Service** — Coming soon.
- **UI Dashboard** — Coming soon.
- **Testing & Evaluation** — Coming soon.

## Limitations & Failure Modes

- **Heavy domain skew:** `hellaswag` (10,042) and `grade-school-math` (7,450) account for ~48% of the 36,497 rows in `routerbench_0shot.pkl`, while small eval subsets like `test-match` (3 rows) and several Chinese benchmarks (15-21 rows) are tiny. Unweighted overall metrics will mostly reflect those two large benchmarks.
- **Pickle loading:** `routerbench_0shot.pkl` is a Python pickle file, so it is sensitive to pandas/numpy version changes across environments and should only be loaded from a trusted source (`withmartian/routerbench`).
- **Placeholder:** Modeling, calibration, and routing failure modes will be documented here as experiments run.
