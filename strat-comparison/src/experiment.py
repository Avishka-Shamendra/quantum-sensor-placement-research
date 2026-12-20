"""Run only sequential methods; read global results from their original folders."""

import csv
import json
from math import isfinite
from pathlib import Path
import shutil
from time import perf_counter
import warnings
from zlib import crc32

from .sources import GLOBAL, PROJECT, SEQUENTIAL_METHODS, GLOBAL_FOLDERS, implementations


def key(row):
    return row["dimension"], row["case"], row["N"]


def output_path(root, mode):
    root = Path(root).resolve()
    if not root.is_relative_to((PROJECT / "results").resolve()) or mode not in ("test", "full"):
        raise ValueError("Outputs must stay inside strat-comparison/results, in test/full mode")
    return root / mode


def prepare(mode="test"):
    _, _, select, signature, _ = implementations()
    full = select("full", GLOBAL / "inputs/extended")
    selected = full if mode == "full" else select(mode, GLOBAL / "inputs/extended")
    dataset_signature = signature(full)
    problems = {}
    for dimension, directory, case, schedule in selected:
        for budget in schedule:
            row = dict(
                dimension=dimension,
                case=case["file"],
                instance_id=case["instance_id"],
                K=case["K"],
                M=case["M"],
                N=budget["N"],
                field_model=case["field_model"],
                phase_scale_c=case["phase_scale_c"],
                N_LB_joint=case["N_LB_joint"],
            )
            if key(row) in problems:
                raise ValueError(f"Duplicate instance-budget: {key(row)}")
            problems[key(row)] = row
    global_rows = []
    for method, folder in GLOBAL_FOLDERS.items():
        directory = GLOBAL / "results/extended" / folder / "full"
        info_path, csv_path = directory / "run_info.json", directory / "results.csv"
        if not info_path.exists() or not csv_path.exists():
            warnings.warn(f"Missing saved global results: {directory}")
            continue
        info = json.loads(info_path.read_text())
        if (
            info.get("dataset_signature") != dataset_signature
            or info["settings"]["method"] != method
            or info["settings"]["mode"] != "full"
        ):
            raise ValueError(f"Global dataset/method mismatch: {directory}")
        if (
            method == "random_sdp"
            and info["settings"].get("baseline") != "single_random_sparse_allocation_v1"
        ):
            raise ValueError("Expected the one-shot sparse Random-SDP baseline")
        seen = set()
        with csv_path.open(newline="") as stream:
            for saved in csv.DictReader(stream):
                identity = (int(saved["dimension"]), saved["case"], int(saved["N"]))
                if identity in seen:
                    raise ValueError(f"Duplicate saved global result: {method}, {identity}")
                seen.add(identity)
                if identity not in problems:
                    continue
                row = dict(
                    problems[identity],
                    method=method,
                    status="failed",
                    minimum_error=None,
                    runtime_seconds=None,
                    failure="",
                    source=str(csv_path.relative_to(GLOBAL)),
                )
                if (
                    saved["method"] != method
                    or int(saved["K"]) != row["K"]
                    or int(saved["M"]) != row["M"]
                    or saved["field_model"] != row["field_model"]
                    or float(saved["phase_scale_c"]) != row["phase_scale_c"]
                    or int(saved["N_LB_joint"]) != row["N_LB_joint"]
                ):
                    raise ValueError(f"Global metadata mismatch: {method}, {identity}")
                try:
                    error, seconds = float(saved["minimum_error"]), float(saved["runtime_seconds"])
                    valid = (
                        saved["status"] in ("heuristic", "optimal")
                        and isfinite(error)
                        and 0 <= error <= 1
                        and isfinite(seconds)
                        and seconds >= 0
                    )
                except (ValueError, TypeError):
                    valid = False
                if valid:
                    row.update(status="ok", minimum_error=error, runtime_seconds=seconds)
                else:
                    row["failure"] = f"Saved global status: {saved.get('status', 'invalid')}"
                global_rows.append(row)
    print(
        f"{mode}: {len(selected):,} instances, {len(problems):,} distinct integer-budget problems."
    )
    return selected, problems, global_rows, dataset_signature


def run_sequential(
    selected,
    problems,
    dataset_signature,
    *,
    mode,
    output_root,
    execute=False,
    resume=True,
    seed=2026,
    beam_width=3,
    max_iterations=30,
    move_sizes=(1, 2, 3),
    time_limit=None,
):
    modules, solvers, _, _, atomic_json = implementations()
    output = output_path(output_root, mode)
    settings = dict(
        mode=mode,
        seed=seed,
        beam_width=beam_width,
        max_iterations=max_iterations,
        move_sizes=list(move_sizes),
        time_limit=time_limit,
        methods=list(SEQUENTIAL_METHODS),
        dataset_signature=dataset_signature,
    )
    info_path = output / "run_info.json"
    if execute and not resume and output.exists():
        shutil.rmtree(output)
    if info_path.exists() and json.loads(info_path.read_text()) != settings:
        raise ValueError(
            "Saved sequential settings differ; run with RESUME=False to overwrite comparison results"
        )
    if execute:
        atomic_json(info_path, settings)
    rows = []
    for index, (dimension, directory, case, schedule) in enumerate(selected, 1):
        phases = None
        for budget in schedule:
            identity = (dimension, case["file"], budget["N"])
            for method in SEQUENTIAL_METHODS:
                path = (
                    output
                    / "solutions"
                    / f"{dimension}d_{Path(case['file']).stem}_n{budget['N']}_{method.lower()}.json"
                )
                if path.exists():
                    if not info_path.exists():
                        raise ValueError("Saved sequential results have no run_info.json")
                    row = json.loads(path.read_text())
                    if (
                        any(row.get(k) != v for k, v in problems[identity].items())
                        or row.get("method") != method
                    ):
                        raise ValueError(f"Saved sequential identity mismatch: {path}")
                    row.pop("decision_tree", None)
                    rows.append(row)
                    continue
                if not execute:
                    continue
                if phases is None:
                    K, M, phases = modules["input_data"].load_phase_input(directory / case["file"])
                    if (K, M) != (case["K"], case["M"]):
                        raise ValueError("Input dimensions disagree with manifest")
                pair_seed = crc32(f"{seed}:{case['instance_id']}:{budget['N']}".encode())
                options = dict(time_limit=time_limit)
                if method in ("Heuristic", "Uniform", "Random"):
                    options["random_seed"] = pair_seed
                if method == "Heuristic":
                    options.update(
                        beam_width=beam_width,
                        max_iterations=max_iterations,
                        move_sizes=tuple(move_sizes),
                    )
                row = dict(
                    problems[identity],
                    method=method,
                    status="ok",
                    minimum_error=None,
                    allocation=None,
                    decision_tree=None,
                    seed=pair_seed,
                    failure="",
                )
                started = perf_counter()
                try:
                    result = solvers[method](K, M, budget["N"], phases, **options)
                    if (
                        not isfinite(result.actual_error)
                        or not 0 <= result.actual_error <= 1
                        or len(result.allocation) != M
                        or sum(result.allocation) != budget["N"]
                        or any(n < 0 for n in result.allocation)
                    ):
                        raise ValueError("Invalid sequential result")
                    row.update(
                        minimum_error=result.actual_error,
                        allocation=list(result.allocation),
                        decision_tree=modules["strategy"].tree_to_dict(result.decision_tree),
                    )
                    if method == "Heuristic":
                        row.update(
                            iterations_run=result.iterations_run,
                            accepted_moves=result.accepted_moves,
                            stopping_reason=result.stopping_reason,
                        )
                except Exception as error:
                    row.update(
                        status="timeout"
                        if isinstance(error, modules["strategy"].SearchTimeout)
                        else "failed",
                        failure=f"{type(error).__name__}: {error}",
                    )
                row["runtime_seconds"] = perf_counter() - started
                atomic_json(path, row)
                row.pop("decision_tree", None)
                rows.append(row)
        if execute:
            print(f"{mode}: {index}/{len(selected)} | {dimension}D | {case['file']}", flush=True)
    return rows
