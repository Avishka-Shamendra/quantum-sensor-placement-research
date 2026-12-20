"""Compare successful runs on common integer budgets."""

import matplotlib.pyplot as plt
import pandas as pd

from .sources import SEQUENTIAL_METHODS, GLOBAL_FOLDERS

METHODS = [*SEQUENTIAL_METHODS, *GLOBAL_FOLDERS]
LABELS = dict(ga_sdp="GA-SDP", sa_sdp="SA-SDP", random_sdp="Random-SDP")


def compare(problems, sequential, saved, output):
    index = ["instance_id", "N", "method"]
    plan = pd.DataFrame(problems.values()).merge(pd.DataFrame({"method": METHODS}), how="cross")
    columns = index + ["status", "minimum_error", "runtime_seconds", "failure"]
    runs = pd.DataFrame(sequential + saved, columns=columns)
    data = plan.merge(runs, on=index, how="left", validate="one_to_one")
    data["status"] = data.status.fillna("missing")
    data["method"] = data.method.replace(LABELS)
    coverage = pd.crosstab([data.dimension, data.method], data.status).reindex(
        columns=["ok", "missing", "failed", "timeout"], fill_value=0
    )
    valid = data.status.eq("ok")
    matched = data[valid.groupby([data.instance_id, data.N]).transform("all")]
    summary = matched.groupby(["dimension", "method"]).minimum_error.agg(
        problems="size", mean_error="mean", median_error="median"
    )
    print(
        f"{len(matched) // len(METHODS):,} of {len(problems):,} problems matched across all seven methods."
    )
    if sequential:
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        coverage.to_csv(tables / "coverage.csv")
        data[~valid].to_csv(tables / "missing_or_failed.csv", index=False)
        matched.to_csv(tables / "matched.csv", index=False)
        summary.to_csv(tables / "summary.csv")
    return coverage, summary, matched


def plot_errors(matched, output):
    styles = [
        ("tab:blue", "o", "-"),
        ("tab:red", "^", "--"),
        ("tab:purple", "v", ":"),
        ("tab:brown", "D", "-."),
        ("tab:orange", "s", "--"),
        ("tab:green", "^", ":"),
        ("tab:gray", "D", "-."),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for d, ax in enumerate(axes, 1):
        group = matched[matched.dimension.eq(d)]
        for method, (color, marker, line) in zip(METHODS, styles):
            label = LABELS.get(method, method)
            means = group[group.method.eq(label)].groupby("N").minimum_error.mean()
            ax.plot(
                means.index,
                means,
                label=label,
                color=color,
                linestyle=line,
                marker=marker,
                markersize=4,
                markerfacecolor="white",
                linewidth=1.5,
            )
        ax.set(title=f"({chr(96 + d)}) {d}D", xlabel="Number of sensors ($N$)")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean discrimination error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    (output / "figures").mkdir(exist_ok=True)
    fig.savefig(output / "figures/error_by_budget.pdf", bbox_inches="tight")
    plt.show()
