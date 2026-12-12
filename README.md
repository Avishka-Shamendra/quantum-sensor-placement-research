# Quantum sensor placement

Companion code for *Sensor Allocation for Spatial Field Discrimination Using Quantum Sensor Networks*.

| Study | Objective |
| --- | --- |
| [Problem 1](problem-1-zero-error/README.md) | Minimize sensor count for perfect sequential discrimination. |
| [Problem 2](problem-2-min-error-seq/README.md) | Minimize sequential discrimination error at a fixed budget. |
| [Target-error study](problem-2-min-error-seq/problem-2-dual/README.md) | Find sequential sensor budgets that meet an error target. |
| [Problem 3](problem-3-multi-location/README.md) | Optimize allocation, input state and global measurement. |
| [Sequential vs. global](problem-2-3-comparison/README.md) | Compare error and sensor uses on matched Problem 3 instances. |

## Setup

Use Python 3.10 or later on macOS or Linux. Run from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

The studies share source modules. Keep the folder structure intact and start each notebook with a fresh kernel. Install Times New Roman locally for the publication figures.

## Reproduction

Follow the study links above for input generation and notebook order. Run cells in order after selecting the mode and execution settings. Start with test mode for a shorter run.

Generated inputs, checkpoints and results are local and excluded from Git. Figure notebooks require completed runs. The sequential versus global comparison uses the extended Problem 3 inputs and saved global results.

[Apache License 2.0](LICENSE)
