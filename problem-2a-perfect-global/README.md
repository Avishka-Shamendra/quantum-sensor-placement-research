# Problem 2A | Perfect global discrimination

Linear programs test whether a sensor allocation admits mutually orthogonal output states.

## Inputs

Run from the repository root. The extended check requires the [Problem 2B inputs](../problem-2b-min-error-global/README.md#inputs).

```bash
python problem-2a-perfect-global/scripts/generate.py --study compact --max-n-ub 60
python problem-2a-perfect-global/scripts/generate.py --study extended --verify
```

## Notebooks

Select `MODE` (`test` or `full`), `RUN_EXPERIMENTS` and `RESUME` in each method notebook.

| Study | Full instances | Methods |
| --- | ---: | --- |
| [Compact](compact-experiments/) | 1,080 | Exhaustive-LP, Greedy-LP, Proportional-LP |
| [Extended](extended-experiments/) | 2,400 | Greedy-LP, Proportional-LP |

[Final figures](final_figures.ipynb) uses verified full results. An incomplete search can return a feasible upper bound. An unsuccessful restricted LP leaves feasibility unresolved.

## Outputs

Runs are under `results/<study>/<method>/<mode>/`. Bounds are shared within each study. Figures and tables are under `results/comparison/full/`.
