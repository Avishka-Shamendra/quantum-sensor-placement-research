"""Paired exhaustive and genetic-search comparisons."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .analysis import write_table
from .dataset import FRACTIONS


def matched_results(records, baseline):
    key = lambda r: (r["dimension"], r["case"], r["N"])
    lookup = {key(r): r for r in baseline}
    if len(lookup) != len(baseline) or len({key(r) for r in records}) != len(records):
        raise ValueError("Duplicate instance/budget results")
    pairs = []
    for joint in records:
        exhaustive = lookup.get(key(joint))
        if exhaustive is None:
            continue
        for name in ("K", "M", "N_LB_joint", "budget_ratio", "target_fractions"):
            if joint[name] != exhaustive[name]:
                raise ValueError(f"Mismatched {name} for {key(joint)}")
        pairs.append(
            dict(
                dimension=joint["dimension"],
                case=joint["case"],
                N=joint["N"],
                budget_ratio=joint["budget_ratio"],
                target_fractions=joint["target_fractions"],
                exhaustive_error=exhaustive["minimum_error"],
                ga_error=joint["minimum_error"],
                error_gap=joint["minimum_error"] - exhaustive["minimum_error"],
                global_gap_upper_bound=max(
                    0.0, joint["minimum_error"] - exhaustive["error_lower_bound"]
                ),
                exhaustive_runtime=exhaustive["runtime_seconds"],
                ga_runtime=joint["runtime_seconds"],
                runtime_speedup=exhaustive["runtime_seconds"] / joint["runtime_seconds"],
                exhaustive_evaluations=exhaustive["sdp_evaluations"],
                ga_evaluations=joint["sdp_evaluations"],
            )
        )
    return pairs


def plot_comparison(records, baseline, output, *, ga_color, exhaustive_color, dpi, gap_tolerance):
    pairs = matched_results(records, baseline)
    if not pairs:
        print("No matching exhaustive results are available for validation.")
        return []
    print(f"Matched {len(pairs):,}/{len(records):,} GA instance/budget pairs.")
    if any(r["error_gap"] < -gap_tolerance for r in pairs):
        print(
            "Some GA errors beat the exhaustive baseline beyond the comparison tolerance; inspect solver certificates."
        )
    output = Path(output)
    write_table(output / "matched_comparison.csv", pairs)
    summary = []
    metrics = (
        "budget_ratio",
        "exhaustive_error",
        "ga_error",
        "error_gap",
        "global_gap_upper_bound",
        "exhaustive_runtime",
        "ga_runtime",
        "runtime_speedup",
        "exhaustive_evaluations",
        "ga_evaluations",
    )
    for dimension in (1, 2):
        for fraction in FRACTIONS:
            selected = [
                r
                for r in pairs
                if r["dimension"] == dimension and fraction in r["target_fractions"]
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
    write_table(output / "comparison_summary.csv", summary)
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figures = []
    for name, ylabel, curves in [
        (
            "validation_error_vs_budget",
            "Mean discrimination error probability",
            [
                ("exhaustive_error", "Exhaustive SDP", exhaustive_color, "-", "o"),
                ("ga_error", "GA-SDP", ga_color, "--", "s"),
            ],
        ),
        (
            "comparison_runtime_vs_budget",
            "Mean runtime per instance and budget (s)",
            [
                ("exhaustive_runtime", "Exhaustive SDP", exhaustive_color, "-", "o"),
                ("ga_runtime", "GA-SDP", ga_color, "--", "s"),
            ],
        ),
        (
            "optimality_gap_vs_budget",
            "Mean error-probability gap",
            [
                ("error_gap", "GA-SDP minus exhaustive", ga_color, "-", "o"),
                (
                    "global_gap_upper_bound",
                    "Certified global gap upper bound",
                    exhaustive_color,
                    "--",
                    "s",
                ),
            ],
        ),
    ]:
        figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
        for dimension, axis in zip((1, 2), axes):
            rows = [r for r in summary if r["dimension"] == dimension]
            for metric, label, color, style, marker in curves:
                axis.plot(
                    [r["budget_ratio"] for r in rows],
                    [r[metric] for r in rows],
                    label=label,
                    color=color,
                    linestyle=style,
                    marker=marker,
                )
            axis.set_title(
                "(a) One-dimensional dataset" if dimension == 1 else "(b) Two-dimensional dataset"
            )
            axis.set_xlabel(r"Mean sensor-budget ratio, $N/N_{\mathrm{LB}}^{\mathrm{joint}}$")
            axis.grid(alpha=0.22)
            if name == "validation_error_vs_budget":
                axis.set_ylim(-0.02, 1.02)
            if name == "optimality_gap_vs_budget":
                axis.axhline(0, color="grey", linewidth=0.8)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.94)
        )
        figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.77, wspace=0.08)
        for extension in ("png", "pdf"):
            figure.savefig(directory / f"{name}.{extension}", dpi=dpi, bbox_inches="tight")
        figures.append(figure)
    return figures


def plot_convergence(records, output, *, color, dpi):
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
    for dimension, axis in zip((1, 2), axes):
        selected = [r for r in records if r["dimension"] == dimension]
        if selected:
            count = max(len(r["convergence_history"]) for r in selected)
            means = [
                np.mean(
                    [
                        r["convergence_history"][min(g, len(r["convergence_history"]) - 1)][
                            "minimum_error"
                        ]
                        for r in selected
                    ]
                )
                for g in range(count)
            ]
            axis.plot(range(count), means, color=color, label="GA-SDP")
        axis.set_title(
            "(a) One-dimensional dataset" if dimension == 1 else "(b) Two-dimensional dataset"
        )
        axis.set_xlabel("Generation")
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Mean best discrimination error probability")
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.77, wspace=0.08)
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"ga_convergence.{extension}", dpi=dpi, bbox_inches="tight")
    return figure
