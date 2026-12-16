# Perfect global discrimination

Minimize the number of sensors for a single global measurement. The extended study matches Problem 3. Compact draws use the same seed sequence with an additional constructive upper bound filter. The search uses integer lower and upper bounds instead of fixed budget fractions.

| Study | K and M | Test | Full | Methods |
| --- | --- | ---: | ---: | --- |
| Compact | 2, 3, 4 | 54 | 1,080 | Exhaustive-LP, Greedy-LP, Proportional-LP |
| Extended | 2, 4, 6, 8 | 96 | 2,400 | Greedy-LP, Proportional-LP |

## Inputs

From the repository root, run `python global-perfect/scripts/generate.py --study compact --max-n-ub 60 --overwrite`. Each group retains 20 draws satisfying the original phase threshold and the sensor bound. The generator prints acceptance rates and saves group counts in each manifest. Archive previous compact results, including shared bounds, before running on resampled inputs because filenames are reused.

For extended inputs, use `python global-perfect/scripts/generate.py --study extended --verify`. Test selects the first replicate of each dimension, field family, K and M combination.

## Execution

Open a notebook in `compact-experiments/` or `extended-experiments/`. Select `MODE = 'test'` or `'full'` and enable `RUN_EXPERIMENTS`. Use `RESUME = True` to reuse completed records and replay interrupted LP decisions. False replaces only that method and mode. Run `comparison.ipynb` after completing both studies in the selected mode.

Results are in `results/<study>/<method>/<mode>/`. Each instance has a JSON record. The summary CSV reports sensor counts, bounds, LP counts, runtime and termination. Shared bounds in `results/<study>/bounds/` include the product input. Each runtime includes the same bound computation time. The comparison uses matched solutions for means and all instances for success rates.

## Numerical decisions

Exhaustive-LP scans increasing totals. Greedy-LP minimizes the worst absolute overlap at each addition. Proportional-LP uses Webster priorities and direct bisection. The default sensor cap is unrestricted. Set `SENSOR_CAP` to an integer to limit the search.

Above 100,000 reflection classes, the heuristics sample 1,024 representatives in compact runs and 4,096 in extended runs using deterministic corner and interior sampling. Exhaustive-LP never samples. A skipped full test or unsuccessful restricted test is unresolved. Set `full_limit=None` for unrestricted full LPs, which can require substantial memory. An incomplete search may return a verified upper bound. Check `complete` and `numerical_optimum` separately from solution availability.

Sector amplitudes are square roots of the saved weights. Product inputs specify independent groups at each site. Residuals use the original complex overlaps. Numerical optimality is subject to solver tolerances.
