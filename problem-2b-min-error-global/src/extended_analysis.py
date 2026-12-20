"""GA/SA experiments using the existing extended manifests and schedules."""

import json
from collections import defaultdict
from pathlib import Path
from .analysis import ROOT
from .dataset import budgets, select_cases

METHODS = dict(ga_sdp="01_GA_SDP", sa_sdp="02_SA_SDP", random_sdp="03_Random_SDP_sparse")
TEST_CASES_PER_GROUP = 30


def experiment_cases(mode, dataset_root=None):
    root = ROOT / "inputs/extended" if dataset_root is None else Path(dataset_root)
    selected = []
    for dimension in (1, 2):
        directory = root / f"{dimension}d"
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["design"]["study"] != "extended":
            raise ValueError("Expected extended datasets")
        for case in select_cases(manifest, "extended", mode):
            schedule = case["budget_schedule"]
            maximum, expected = budgets(case["N_LB_joint"], cap=50)
            if (
                schedule != expected
                or case["sensor_budgets"] != [b["N"] for b in schedule]
                or case["N_max"] != maximum
            ):
                raise ValueError(f"Invalid extended budget schedule: {case['file']}")
            selected.append((dimension, directory, case, schedule))
    if mode == "test":
        groups = defaultdict(list)
        for entry in selected:
            groups[entry[0], entry[2]["field_model"]].append(entry)
        selected = []
        for _, group in sorted(groups.items()):
            group.sort(key=lambda entry: (entry[2]["K"], entry[2]["M"], entry[2]["file"]))
            count = min(TEST_CASES_PER_GROUP, len(group))
            indices = (
                [i * (len(group) - 1) // (count - 1) for i in range(count)] if count > 1 else [0]
            )
            selected.extend(group[i] for i in indices)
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
            sensor_budgets=[entry["N"] for entry in schedule],
            max_sector_dimension=case["K"] * (case["K"] - 1) + 1,
            sdp_matrix_dimension=case["K"],
        )
        for dimension, _, case, schedule in experiment_cases(mode, dataset_root)
    ]


def run_extended(method, mode="test", **settings):
    if method not in METHODS:
        raise ValueError("Unsupported extended method")
    from .compact_analysis import run_compact

    return run_compact(method, mode, study="extended", **settings)
