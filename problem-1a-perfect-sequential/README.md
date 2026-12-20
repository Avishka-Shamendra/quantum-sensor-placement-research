# Problem 1A | Perfect sequential discrimination

Dynamic programming (DP) minimizes the number of sensors needed to distinguish all field pairs. Greedy provides an approximation.

## Inputs

Follow the [repository setup](../README.md#setup). Generate missing benchmarks from the repository root.

```bash
python problem-1a-perfect-sequential/scripts/generate_benchmarks.py all
```

## Notebooks

Set `RUN_MODE` to `test` or `full`.

- [01 Solution methods](01_solution_method_analysis.ipynb) evaluates DP and Greedy.
- [02 Minimum sensor trends](02_minimum_sensor_trends.ipynb) summarizes optimal budgets.
- [03 Global lower bound](03_global_seq_comparison.ipynb) compares sequential budgets with an integer-program lower bound. The bound alone does not establish achievability.
- [04 Sensor savings](04_sensor_savings.ipynb) compares saved DP results with the best single location.
- [Final figures](final_figures.ipynb) uses full results from 01 and 04.

With `REUSE_SAVED_RESULTS=True`, notebooks 02 and 03 reuse compatible DP results and solve missing cases.

## Outputs

Study results are under `results/{methods,nmin,global,sensor_savings}/{test,full}/`. Publication figures and tables are under `results/final/`.
