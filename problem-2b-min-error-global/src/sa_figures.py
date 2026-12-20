"""Three-method comparisons on the common instance/budget intersection."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .analysis import write_table
from .dataset import FRACTIONS


def match_methods(exhaustive, ga, sa):
    lookups = []
    for records in (exhaustive, ga, sa):
        lookup = {(r["dimension"], r["case"], r["N"]): r for r in records}
        if len(lookup) != len(records):
            raise ValueError("Duplicate instance/budget results")
        lookups.append(lookup)
    matched = []
    for key in sorted(set(lookups[0]) & set(lookups[1]) & set(lookups[2])):
        rows = [lookup[key] for lookup in lookups]
        for name in ("K", "M", "N_LB_joint", "budget_ratio", "target_fractions"):
            if any(r[name] != rows[0][name] for r in rows[1:]):
                raise ValueError(f"Mismatched {name} for {key}")
        matched.append(dict(zip(("exhaustive", "ga", "sa"), rows)))
    return matched


def comparison_rows(matched):
    rows = []
    for group in matched:
        baseline = group["exhaustive"]
        row = {
            name: baseline[name]
            for name in ("dimension", "case", "N", "budget_ratio", "target_fractions")
        }
        for method, r in group.items():
            row.update(
                {
                    f"{method}_{name}": r[name]
                    for name in ("minimum_error", "runtime_seconds", "sdp_evaluations")
                }
            )
            if method != "exhaustive":
                row[f"{method}_error_gap"] = r["minimum_error"] - baseline["minimum_error"]
                row[f"{method}_global_gap_upper_bound"] = max(
                    0.0, r["minimum_error"] - baseline["error_lower_bound"]
                )
                row[f"{method}_runtime_speedup"] = (
                    baseline["runtime_seconds"] / r["runtime_seconds"]
                )
        rows.append(row)
    return rows


def axes_pair(ylabel, xlabel):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
    for dimension, axis in zip((1, 2), axes):
        axis.set_title(
            "(a) One-dimensional dataset" if dimension == 1 else "(b) Two-dimensional dataset"
        )
        axis.set_xlabel(xlabel)
        axis.grid(alpha=0.22)
    axes[0].set_ylabel(ylabel)
    return figure, axes


def save_figure(figure, axes, output, name, dpi):
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.99), ncol=3
    )
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.77, wspace=0.08)
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{extension}", dpi=dpi, bbox_inches="tight")
    return figure


def plot_sa_convergence(records, output, *, color, dpi):
    figure, axes = axes_pair("Mean best discrimination error probability", "SA proposal iteration")
    for dimension, axis in zip((1, 2), axes):
        selected = [r for r in records if r["dimension"] == dimension]
        if selected:
            count = max(len(r["convergence_history"]) for r in selected)
            means = [
                np.mean(
                    [
                        r["convergence_history"][min(i, len(r["convergence_history"]) - 1)][
                            "minimum_error"
                        ]
                        for r in selected
                    ]
                )
                for i in range(count)
            ]
            axis.plot(range(count), means, color=color, label="SA-SDP")
    return save_figure(figure, axes, output, "sa_convergence", dpi)


def convergence_rows(matched):
    rows = []
    for dimension in (1, 2):
        selected = [g for g in matched if g["sa"]["dimension"] == dimension]
        if not selected:
            continue
        histories = [g[m]["convergence_history"] for g in selected for m in ("ga", "sa")]
        start = max(h[0]["sdp_evaluations"] for h in histories)
        grid = sorted(
            {
                entry["sdp_evaluations"]
                for h in histories
                for entry in h
                if entry["sdp_evaluations"] >= start
            }
        )
        for calls in grid:
            row = dict(
                dimension=dimension,
                sdp_evaluations=calls,
                instances=len(selected),
                exhaustive=float(np.mean([g["exhaustive"]["minimum_error"] for g in selected])),
            )
            for method in ("ga", "sa"):
                values = []
                for group in selected:
                    history = group[method]["convergence_history"]
                    index = (
                        np.searchsorted(
                            [h["sdp_evaluations"] for h in history], calls, side="right"
                        )
                        - 1
                    )
                    values.append(history[index]["minimum_error"])
                row[method] = float(np.mean(values))
            rows.append(row)
    return rows


def plot_three_method_comparison(exhaustive, ga, sa, output, *, colors, dpi, gap_tolerance):
    matched = match_methods(exhaustive, ga, sa)
    if not matched:
        print("No common Exhaustive SDP, GA-SDP and SA-SDP instance/budget pairs are available.")
        return []
    print(
        f"Matched {len(matched):,}/{len(sa):,} SA instance/budget pairs across all three methods."
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = comparison_rows(matched)
    write_table(output / "three_method_comparison.csv", rows)
    if any(r[f"{m}_error_gap"] < -gap_tolerance for r in rows for m in ("ga", "sa")):
        print(
            "Some heuristic errors beat the exhaustive baseline beyond tolerance; inspect solver certificates."
        )
    metrics = [k for k in rows[0] if k not in ("dimension", "case", "N", "target_fractions")]
    summary = []
    for dimension in (1, 2):
        for fraction in FRACTIONS:
            selected = [
                r for r in rows if r["dimension"] == dimension and fraction in r["target_fractions"]
            ]
            if selected:
                summary.append(
                    dict(
                        dimension=dimension,
                        target_fraction=fraction,
                        instances=len(selected),
                        **{m: float(np.mean([r[m] for r in selected])) for m in metrics},
                    )
                )
    write_table(output / "three_method_summary.csv", summary)
    styles = dict(
        exhaustive=("Exhaustive SDP", "-", "o"), ga=("GA-SDP", "--", "s"), sa=("SA-SDP", "-.", "^")
    )
    figures = []
    xlabel = r"Mean sensor-budget ratio, $N/N_{\mathrm{LB}}^{\mathrm{joint}}$"
    for metric, ylabel, name, methods in [
        (
            "runtime_seconds",
            "Mean runtime per instance and budget (s)",
            "three_method_runtime",
            tuple(styles),
        ),
        (
            "error_gap",
            "Mean error-probability gap to exhaustive SDP",
            "three_method_optimality_gap",
            ("ga", "sa"),
        ),
        (
            "global_gap_upper_bound",
            "Mean certified global gap upper bound",
            "three_method_gap_bound",
            ("ga", "sa"),
        ),
        (
            "minimum_error",
            "Mean discrimination error probability",
            "three_method_validation_error",
            tuple(styles),
        ),
    ]:
        figure, axes = axes_pair(ylabel, xlabel)
        for dimension, axis in zip((1, 2), axes):
            selected = [r for r in summary if r["dimension"] == dimension]
            for method in methods:
                label, style, marker = styles[method]
                axis.plot(
                    [r["budget_ratio"] for r in selected],
                    [r[f"{method}_{metric}"] for r in selected],
                    color=colors[method],
                    label=label,
                    linestyle=style,
                    marker=marker,
                )
            if metric == "minimum_error":
                axis.set_ylim(-0.02, 1.02)
            if metric == "error_gap":
                axis.axhline(0, color="grey", linewidth=0.8)
        figures.append(save_figure(figure, axes, output, name, dpi))
    convergence = convergence_rows(matched)
    write_table(output / "three_method_convergence.csv", convergence)
    figure, axes = axes_pair(
        "Mean best discrimination error probability",
        "Cumulative SDP solver calls per instance and budget",
    )
    for dimension, axis in zip((1, 2), axes):
        selected = [r for r in convergence if r["dimension"] == dimension]
        for method in styles:
            label, style, _ = styles[method]
            if method == "exhaustive":
                label += " (final)"
            axis.step(
                [r["sdp_evaluations"] for r in selected],
                [r[method] for r in selected],
                where="post",
                color=colors[method],
                label=label,
                linestyle=style,
            )
    figures.insert(0, save_figure(figure, axes, output, "three_method_convergence", dpi))
    return figures
