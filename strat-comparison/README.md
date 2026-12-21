# Sequential vs. global discrimination

Each comparison uses the global study's field instances and locations. Minimum-error comparisons also match each distinct integer sensor budget.

## Inputs

Use the [Problem 2A](../problem-2a-perfect-global/) and [Problem 2B](../problem-2b-min-error-global/) inputs and saved full results. Test mode selects a subset of the same inputs.

## Notebooks

| Notebook | Sequential | Global |
| --- | --- | --- |
| [01 Perfect, small](01_perfect_small.ipynb) | Exact DP | Exhaustive-LP |
| [02 Perfect, large](02_perfect_large.ipynb) | Exact DP | Proportional-LP |
| [03 Minimum error, small](03_minimum_error_small.ipynb) | Exhaustive | Exhaustive-SDP |
| [04 Minimum error, large](04_minimum_error_large.ipynb) | Heuristic | GA-SDP |

Run each independently. Select `MODE` (`test` or `full`) and enable `RUN_EXPERIMENTS`. With `RESUME=True`, each completed sequential solution is reused. Setting it to `False` bypasses the selected mode's checkpoints. Matching external results remain eligible in either case.

## Outputs

Each notebook writes `solutions/`, `results.csv` and `comparison.pdf` under `results/<notebook>/<mode>/`. Plots pool matched observations across dimensions. The CSV records failures and, for minimum error, expected sensor uses across all tree paths and the global cost of one use per sensor.

Perfect comparisons plot sensor count against field count and location count. Minimum-error comparisons plot discrimination error and expected sensor uses against the allocated budget.

Notebook 04 can reuse saved Heuristic trees in `results/full/solutions/` with their matching `results/full/run_info.json`. These files are independent of the original experiment notebook.
