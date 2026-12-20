"""Resumable exhaustive experiments on the compact datasets."""

import csv
import json
from math import comb
from pathlib import Path
from .dataset import budgets, select_cases, COMPACT_K_VALUES

ROOT = Path(__file__).resolve().parents[1]


def experiment_cases(mode, dataset_root=None):
    root = ROOT / "inputs/compact" if dataset_root is None else Path(dataset_root)
    if root.name == "extended":
        raise ValueError("SDP experiments use compact datasets only")
    selected = []
    for dimension in (1, 2):
        directory = root / f"{dimension}d"
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["design"]["study"] != "compact":
            raise ValueError("SDP experiments use compact datasets only")
        manifest = dict(
            manifest, cases=[c for c in manifest["cases"] if c["K"] in COMPACT_K_VALUES]
        )
        for case in select_cases(manifest, "compact", mode):
            _, schedule = budgets(case["N_LB_joint"])
            selected.append((dimension, directory, case, schedule))
    return selected


def experiment_plan(mode="test", dataset_root=None):
    return [
        dict(
            dimension=dimension,
            case=case["file"],
            field_model=case["field_model"],
            K=case["K"],
            M=case["M"],
            N_LB_joint=case["N_LB_joint"],
            sensor_budgets=[b["N"] for b in schedule],
            sdp_evaluations=sum(comb(b["N"] + case["M"] - 1, case["M"] - 1) for b in schedule),
        )
        for dimension, _, case, schedule in experiment_cases(mode, dataset_root)
    ]


def write_table(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            for row in rows
        )


def run_analysis(
    mode="test",
    *,
    resume=True,
    solver="SCS",
    eps=1e-7,
    tolerance=1e-5,
    max_iters=100_000,
    dataset_root=None,
    output=None,
):
    from .compact_analysis import run_compact

    return run_compact(
        "exhaustive_sdp",
        mode,
        resume=resume,
        dataset_root=dataset_root,
        output=output,
        sdp=dict(solver=solver, eps=eps, tolerance=tolerance, max_iters=max_iters),
    )
