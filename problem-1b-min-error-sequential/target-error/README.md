# Problem 1B | Target-error sensor budgets

VND with beam search and Greedy find feasible budgets for a target discrimination error. Global minimality is not guaranteed.

## Inputs

Follow the [repository setup](../../README.md#setup) and prepare the [Problem 1B extended inputs](../README.md#inputs).

## Notebook

Open [01 Extended analysis](01_extended_analysis.ipynb). Set `RUN_MODE` to `compact` or `full` and select `METHODS`. Set `RUN_ANALYSIS=True` to search or `False` to load `SAVED_RESULTS`. Use `RESUME=True` to reuse compatible checkpoints.

## Outputs

Results are under `results/{compact,full}/`. Shared checkpoints are under `results/cache/`. Retain `compatible_signatures.json` for checkpoint compatibility.
