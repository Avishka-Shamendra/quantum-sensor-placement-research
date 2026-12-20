# Sensor Allocation for Spatial Field Discrimination Using Quantum Sensor Networks

| Study | Objective |
| --- | --- |
| [1A · Perfect sequential discrimination](problem-1a-perfect-sequential/) | Minimize the sensor count for error-free pairwise tests. |
| [1B · Minimum-error sequential discrimination](problem-1b-min-error-sequential/) | Optimize allocation and the decision tree at a fixed budget. |
| [2A · Perfect global discrimination](problem-2a-perfect-global/) | Minimize the sensor count for perfect collective discrimination. |
| [2B · Minimum-error global discrimination](problem-2b-min-error-global/) | Optimize allocation, input state and collective measurement at a fixed budget. |
| [Strategy comparison](strat-comparison/) | Compare error and sensor uses at matched budgets. |

## Setup

Use Python 3.10 or later on macOS or Linux. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

## Reproduction

Follow the study READMEs for input generation and notebook order. Prepare 1B inputs before 2B, then use 2B for the 2A input check and strategy comparison. Open each notebook in a fresh kernel and review the run mode and resume settings before execution.

Each study uses `final_figures.ipynb` for publication figures and tables. Install Times New Roman locally for the figures. Generated inputs, checkpoints and results stay local and are excluded from Git.

[Apache License 2.0](LICENSE)
