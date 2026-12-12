# Problem 3 | Global minimum-error discrimination

Semidefinite programming (SDP) optimizes the input state and measurement for a candidate allocation or excitation set.

## Inputs

Follow the [repository setup](../README.md#setup). The extended generator requires the [Problem 2 extended inputs](../problem-2-min-error-seq/README.md#inputs). To generate both studies in an empty input directory, run from the repository root.

```bash
python problem-3-multi-location/scripts/generate_benchmarks.py --output problem-3-multi-location/inputs
```

## Notebooks

Set `MODE` to `test` or `full`. Enable `RUN_EXPERIMENTS` to solve cases. Use `RESUME=True` to continue a compatible run. Each method runs independently.

| Study | Full instances | Sensor cap | Methods |
| --- | ---: | ---: | --- |
| [Compact](compact-experiments/) | 1,080 | 7 | Exhaustive-SDP, GA-SDP, SA-SDP, Random-SDP |
| [Extended](extended-experiments/) | 2,400 | 50 | GA-SDP, SA-SDP, Random-SDP |

[Comparison](comparison.ipynb) matches successful full results by dimension, instance and integer budget. It uses Exhaustive-SDP as the compact reference and Random-SDP as the extended baseline.

## Outputs

Method results are under `results/{compact,extended}/<method>/{test,full}/`. Comparison figures and tables are under `results/comparison/`.
