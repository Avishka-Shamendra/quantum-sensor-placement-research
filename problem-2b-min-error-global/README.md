# Problem 2B | Minimum-error global discrimination

Semidefinite programming (SDP) optimizes the input state and measurement for a candidate allocation or excitation set.

## Inputs

Follow the [repository setup](../README.md#setup). The extended generator requires the [Problem 1B extended inputs](../problem-1b-min-error-sequential/README.md#inputs). To generate both studies in an empty input directory, run from the repository root.

```bash
python problem-2b-min-error-global/scripts/generate_benchmarks.py --output problem-2b-min-error-global/inputs
```

## Notebooks

Set `MODE` to `test` or `full`. Enable `RUN_EXPERIMENTS` to solve cases. Use `RESUME=True` to continue a compatible run. Each method runs independently.

| Study | Full instances | Sensor cap | Methods |
| --- | ---: | ---: | --- |
| [Compact](compact-experiments/) | 1,080 | 7 | Exhaustive-SDP, GA-SDP, SA-SDP, Random-SDP |
| [Extended](extended-experiments/) | 2,400 | 50 | GA-SDP, SA-SDP, Random-SDP |

[Final figures](final_figures.ipynb) matches successful full results by dimension, instance and integer budget. It uses Exhaustive-SDP as the compact reference and Random-SDP as the extended baseline.

## Outputs

Runs are under `results/<study>/<method>/<mode>/`. Figures and tables are under `results/comparison/full/`.
