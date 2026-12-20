# Sequential vs. global discrimination

The comparison evaluates sequential and global methods on the same field instances, sensing locations and integer sensor budgets.

## Inputs

Follow the [repository setup](../README.md#setup). Prepare the [Problem 2B extended inputs and full results](../problem-2b-min-error-global/README.md) for GA-SDP, SA-SDP and Random-SDP.

## Notebooks

- [01 Sequential experiments](01_sequential_vs_global.ipynb) runs Heuristic, Greedy, Uniform and Random. Set `MODE` to `test` or `full` and enable `RUN_EXPERIMENTS`. Both modes reuse saved global results. With execution enabled, `RESUME=False` replaces the selected comparison mode.
- [Final figures](final_figures.ipynb) compares saved Sequential Heuristic and GA-SDP results at matched allocated budgets. Sequential sensor uses include every decision path, weighted by its probability. A global measurement uses all allocated sensors once.

## Outputs

Sequential solutions, coverage reports, tables and figures are under `results/{test,full}/`.
