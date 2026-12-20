# Problem 1B | Minimum-error sequential discrimination

The sequential heuristic combines variable neighborhood descent (VND) for allocation with beam search for decision trees.

## Inputs

Follow the [repository setup](../README.md#setup). Generate missing benchmarks from the repository root.

```bash
python problem-1b-min-error-sequential/scripts/generate_compact_benchmarks.py all
python problem-1b-min-error-sequential/scripts/generate_benchmarks.py all
```

## Notebooks

Set `RUN_MODE` to `test` or `full`. Set `RUN_ANALYSIS=True` to evaluate cases or `False` to load saved results. Use `RESUME=True` to reuse compatible checkpoints.

- [01 Compact study](01_compact_analysis.ipynb) compares Exhaustive, Heuristic, Greedy, Uniform and Random.
- [02 Extended study](02_extended_analysis.ipynb) evaluates the four scalable methods.
- [03 Ablation study](03_ablation_analysis.ipynb) isolates allocation and tree construction. It requires completed 02 results in the same mode with no time limit.
- [Final figures](final_figures.ipynb) uses full results from 01 through 03.

The [target-error study](target-error/README.md) uses the extended inputs.

## Outputs

Study results are under `results/{compact,extended,ablation}/{test,full}/`. Publication figures and tables are under `results/final/full/`. Retain `storage_compatibility.json` for checkpoint compatibility.
