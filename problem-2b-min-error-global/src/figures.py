"""Matched-budget error and runtime plots in the shared study style."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .analysis import write_table
from .dataset import FRACTIONS


def summarize(records):
    rows = []
    for dimension in (1, 2):
        for fraction in FRACTIONS:
            selected = [
                r
                for r in records
                if r["dimension"] == dimension and fraction in r["target_fractions"]
            ]
            if not selected:
                continue
            rows.append(
                dict(
                    dimension=dimension,
                    target_fraction=fraction,
                    instances=len(selected),
                    **{
                        name: float(np.mean([r[name] for r in selected]))
                        for name in (
                            "budget_ratio",
                            "minimum_error",
                            "runtime_seconds",
                            "sdp_evaluations",
                        )
                    },
                )
            )
    return rows


def plot_results(records, output, *, label="Exhaustive SDP", color="#1f77b4", dpi=200):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(records)
    write_table(output / "summary.csv", summary)
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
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
    figures = []
    for metric, ylabel, name in [
        ("minimum_error", "Mean discrimination error probability", "error_vs_budget"),
        ("runtime_seconds", "Mean runtime per instance and budget (s)", "runtime_vs_budget"),
    ]:
        figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
        for dimension, axis in zip((1, 2), axes):
            rows = [r for r in summary if r["dimension"] == dimension]
            axis.plot(
                [r["budget_ratio"] for r in rows],
                [r[metric] for r in rows],
                label=label,
                color=color,
                marker="o",
                linestyle="-",
            )
            axis.set_title(
                "(a) One-dimensional dataset" if dimension == 1 else "(b) Two-dimensional dataset"
            )
            axis.set_xlabel(r"Mean sensor-budget ratio, $N/N_{\mathrm{LB}}^{\mathrm{joint}}$")
            axis.grid(alpha=0.22)
            if metric == "minimum_error":
                axis.set_ylim(-0.02, 1.02)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.94)
        )
        figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.77, wspace=0.08)
        figure.savefig(directory / f"{name}.png", dpi=dpi, bbox_inches="tight")
        figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
        figures.append(figure)
    return figures


def plot_convergence(records, output, *, method, color, dpi=200):
    step = "generation" if method == "ga_sdp" else "iteration"
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
    for dimension, axis in zip((1, 2), axes):
        selected = [r for r in records if r["dimension"] == dimension]
        if selected:
            last = max(r["convergence_history"][-1][step] for r in selected)
            means = []
            for i in range(last + 1):
                errors = [
                    r["convergence_history"][min(i, len(r["convergence_history"]) - 1)][
                        "minimum_error"
                    ]
                    for r in selected
                ]
                valid = [error for error in errors if error is not None]
                means.append(np.mean(valid) if valid else np.nan)
            axis.plot(
                range(last + 1),
                means,
                color=color,
                label="GA-SDP" if step == "generation" else "SA-SDP",
            )
        axis.set_title(
            "(a) One-dimensional dataset" if dimension == 1 else "(b) Two-dimensional dataset"
        )
        axis.set_xlabel(step.capitalize())
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Mean running minimum\ndiscrimination error probability")
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.77, wspace=0.08)
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"convergence.{extension}", dpi=dpi, bbox_inches="tight")
    return figure
