"""Sensing costs of saved sequential trees and global measurements."""

import json
from math import ceil, isclose, pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sources import implementations


def tree_cost(row, phases):
    model = implementations()[0]["strategy"].OutcomeModel(row["K"], row["M"], row["N"], phases)
    rounds = uses = success = 0.0
    totals = [0.0] * model.K
    stack = [(row["decision_tree"], [1.0] * model.K)]
    while stack:
        node, mass = stack.pop()
        if "declared_field" in node:
            for k, probability in enumerate(mass):
                totals[k] += probability
            success += mass[node["declared_field"]] / model.K
            continue
        pair, m = tuple(node["pair"]), node["location"]
        n = row["allocation"][m]
        gap = abs(model.phases[tuple(sorted(pair))][m])
        reach = sum(mass) / model.K
        rounds += reach
        uses += reach * (min(n, ceil(pi / gap)) if gap else n)
        # A wrong elimination still incurs the costs of subsequent tests.
        keep_i = model.probabilities(pair, m, n)
        left = [w * (1 - p) for w, p in zip(mass, keep_i)]
        right = [w * p for w, p in zip(mass, keep_i)]
        stack.extend([(node["discard_i"], left), (node["discard_j"], right)])
    if any(not isclose(p, 1.0, rel_tol=0.0, abs_tol=1e-12) for p in totals):
        raise ValueError(f"Invalid path probabilities for {row['instance_id']}, N={row['N']}")
    if not isclose(1 - success, row["minimum_error"], abs_tol=1e-9):
        raise ValueError(f"Tree error mismatch for {row['instance_id']}, N={row['N']}")
    return rounds, uses


def resource_comparison(selected, saved, output, signature, tolerance=1e-5):
    if json.loads((output / "run_info.json").read_text())["dataset_signature"] != signature:
        raise ValueError("Sequential results do not match the extended dataset")
    load = implementations()[0]["input_data"].load_phase_input
    ga = {
        (r["instance_id"], r["N"]): r
        for r in saved
        if r["method"] == "ga_sdp" and r["status"] == "ok"
    }
    rows = []
    for d, directory, case, schedule in selected:
        phases = None
        for entry in schedule:
            n = entry["N"]
            identity = case["instance_id"], n
            path = output / "solutions" / f"{d}d_{Path(case['file']).stem}_n{n}_heuristic.json"
            if identity not in ga or not path.exists():
                continue
            seq = json.loads(path.read_text())
            if seq["status"] != "ok":
                continue
            if seq["method"] != "Heuristic" or (seq["instance_id"], seq["N"]) != identity:
                raise ValueError(f"Mismatched solution in {path}")
            if phases is None:
                _, _, phases = load(directory / case["file"])
            rounds, uses = tree_cost(seq, phases)
            delta = seq["minimum_error"] - ga[identity]["minimum_error"]
            for method, count, cost, record in [
                ("Heuristic", rounds, uses, seq),
                ("GA-SDP", 1, n, ga[identity]),
            ]:
                rows.append(
                    dict(
                        dimension=d,
                        instance_id=identity[0],
                        N=n,
                        method=method,
                        rounds=count,
                        sensor_uses=cost,
                        error=record["minimum_error"],
                        win_pct=100 * ((delta if method == "Heuristic" else -delta) < -tolerance),
                        tie_pct=100 * (abs(delta) <= tolerance),
                    )
                )
    total = sum(len(schedule) for _, _, _, schedule in selected)
    print(f"{len(rows) // 2:,} of {total:,} Heuristic and GA-SDP pairs matched.")
    if not rows:
        raise ValueError("No matched solutions")
    data = pd.DataFrame(rows)
    if data.duplicated(["instance_id", "N", "method"]).any():
        raise ValueError("Duplicate instance-budget results")
    summary = data.groupby(["dimension", "method"]).agg(
        pairs=("N", "size"),
        mean_allocated=("N", "mean"),
        mean_rounds=("rounds", "mean"),
        mean_sensor_uses=("sensor_uses", "mean"),
        mean_error=("error", "mean"),
        win_pct=("win_pct", "mean"),
        tie_pct=("tie_pct", "mean"),
    )
    (output / "tables").mkdir(exist_ok=True)
    data.to_csv(output / "tables/sensing_resources.csv", index=False)
    summary.to_csv(output / "tables/resource_summary.csv")

    return data, summary


def plot_resources(data, output, samples, seed):
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 15,
            "axes.titlesize": 15,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    rng = np.random.default_rng(seed)
    methods = ["Heuristic", "GA-SDP"]
    styles = [("Sequential Heuristic", "#1f77b4", "-", "o"), ("GA-SDP", "#ff7f0e", "--", "s")]
    for d in (1, 2):
        group = data[data.dimension == d]
        estimates = []
        for n, block in group.groupby("N"):
            # Each row pairs both methods and metrics for one instance at N.
            values = block.pivot(
                index="instance_id", columns="method", values=["error", "sensor_uses"]
            )
            values = values.reindex(columns=methods, level="method").to_numpy()
            weights = rng.multinomial(
                len(values), np.full(len(values), 1 / len(values)), size=samples
            )
            bounds = np.quantile(weights @ values / len(values), [0.025, 0.975], axis=0)
            estimates.append((n, np.vstack([values.mean(axis=0), bounds])))
        budgets, stats = zip(*estimates)
        stats = np.stack(stats)
        for j, (title, label) in enumerate(
            [
                ("Discrimination error", "Mean discrimination error"),
                ("Sensor uses", "Mean sensor uses"),
            ]
        ):
            i = 2 * j + d - 1
            ax = axes[i]
            if d == 2:
                ax.sharey(axes[i - 1])
                ax.sharex(axes[i - 1])
            for k, (name, color, line, marker) in enumerate(styles):
                mean, low, high = stats[:, :, 2 * j + k].T
                ax.plot(
                    budgets,
                    mean,
                    label=name,
                    color=color,
                    linestyle=line,
                    marker=None if j == 1 and k == 1 else marker,
                    linewidth=1.5,
                    markersize=4,
                    markerfacecolor="white",
                )
                ax.fill_between(budgets, low, high, color=color, alpha=0.10, linewidth=0)
            ax.set(
                title=f"({chr(97 + i)}) {d}D: {title}",
                xlabel="Number of sensors ($N$)",
                ylabel=label,
            )
            ax.grid(axis="y", color="#ddd", linewidth=0.6, alpha=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1)
    (output / "figures").mkdir(exist_ok=True)
    fig.savefig(output / "figures/sequential_vs_global.pdf", bbox_inches="tight")
    plt.show()
