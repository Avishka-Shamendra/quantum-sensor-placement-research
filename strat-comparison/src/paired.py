"""Matched sequential and global comparisons on the global study inputs."""

import csv
import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from zlib import crc32

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .resources import tree_cost
from .sources import GLOBAL, PROJECT, ROOT, _load, implementations

DP = ROOT / "problem-1a-perfect-sequential"
SEQ = ROOT / "problem-1b-min-error-sequential"
LP = ROOT / "problem-2a-perfect-global"
HEURISTIC = dict(beam_width=3, max_iterations=30, move_sizes=[1, 2, 3])
SEED = 2026


def read(path):
    return json.loads(path.read_text())


def phase_key(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sequential_index(cases, perfect):
    """Match original sequential records by input contents, independently of filenames."""
    wanted = {(d, phase_key(folder / c["file"])): c for d, folder, c, _ in cases}
    saved = {}
    if perfect:
        path = DP / "results/nmin/full/tables/case_budgets.csv"
        if path.exists():
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    key = int(row["spatial_dimension"]), row["input_sha256"]
                    if key in wanted and int(row["generation_seed"]) == wanted[key]["generation_seed"]:
                        saved[key] = dict(N=int(row["N_min"]), source="1A")
    for study, prefix in [("compact", "compact_"), ("extended", "")]:
        records = SEQ / "results" / study / "full/records.jsonl"
        if not perfect and (study != "compact" or not records.exists()):
            continue
        matches = {}
        for d in (1, 2):
            directory = SEQ / "inputs" / f"{prefix}benchmark_{d}d"
            manifest = directory / "manifest.json"
            if not manifest.exists():
                continue
            for c in read(manifest)["cases"]:
                path = directory / c["file"]
                if not path.exists():
                    continue
                key = d, phase_key(path)
                if key not in wanted:
                    continue
                original = wanted[key]
                if any(c[field] != original[field] for field in (
                    "generation_seed", "field_model", "field_parameters", "sensor_locations"
                )):
                    continue
                if perfect:
                    saved.setdefault(key, dict(N=c["minimum_sensors_for_zero_error"], source="1B DP"))
                else:
                    matches[directory.name, path.stem] = key
        if matches:
            with records.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    key = matches.get((r["dataset"], r["case"]))
                    if key and r["method"] == "Exhaustive" and r["status"] == "ok":
                        saved[(*key, r["N"])] = dict(
                            minimum_error=r["actual_error"], allocation=r["allocation"],
                            decision_tree=r["decision_tree"], source="1B",
                        )
    return saved


def perfect_inputs(study, mode):
    _load("_qsn_lp", LP / "src/__init__.py", package=True)
    api = import_module("_qsn_lp.study")
    method = "exhaustive" if study == "compact" else "proportional"
    folder = LP / "results" / study / method / "full"
    config = read(folder / "settings.json")
    if (config["study"], config["method"], config["mode"]) != (study, method, "full"):
        raise ValueError("Unexpected LP run settings")
    if study == "compact" and config.get("dataset_id") != api.compact_dataset_id():
        raise ValueError("LP inputs differ from the saved run")
    cases = []
    for d in (1, 2):
        directory = LP / "inputs" / study / f"{d}d"
        selected = api.select_cases(read(directory / "manifest.json"), study, mode)
        cases.extend((d, directory, c, [None]) for c in selected)

    def global_count(d, case, phases):
        path = folder / (case["instance_id"] + ".json")
        if not path.exists():
            raise ValueError("Missing LP result")
        r = read(path)
        if (r["method"] != method or r["dimension"] != f"{d}d"
                or any(r[k] != case[k] for k in ("instance_id", "K", "M", "field_model"))):
            raise ValueError("LP identity mismatch")
        if r["status"] != "solved" or (method == "exhaustive" and not r["numerical_optimum"]):
            raise ValueError(r["termination"])
        # Check the stored state against the actual phases, including product inputs.
        n = np.asarray(r["allocation"])
        state = r["input_state"]
        used = np.zeros(case["M"], dtype=int)
        overlap = np.ones(len(phases), complex)
        tol = config["lp"]["tolerance"]
        for group in state.get("groups", [state]):
            sites = [group["site"]] if "site" in group else np.arange(case["M"])
            counts = [group["sensors"]] if "site" in group else n
            used[sites] += counts
            p = np.asarray(group["weights"])
            w = np.asarray(group["sectors"]).reshape(len(p), len(sites))
            if ((p < 0).any() or abs(p.sum() - 1) > tol or (w < 0).any()
                    or (w > counts).any() or (w % 1).any()):
                raise ValueError("Invalid LP input state")
            overlap *= np.exp(-1j * (phases[:, sites] @ w.T)) @ p
        if not (np.array_equal(used, n) and sum(n) == r["N"] and abs(overlap).max() <= tol):
            raise ValueError("LP verification failed")
        return dict(global_N=r["N"], global_complete=r["complete"])

    return cases, global_count


def error_inputs(study, mode):
    _, _, extended, signature, _ = implementations()
    small = study == "compact"
    select = import_module("_qsn_global.analysis").experiment_cases if small else extended
    full = select("full")
    cases = full if mode == "full" else select(mode)
    method, name = ("exhaustive_sdp", "01_optimal_solution") if small else ("ga_sdp", "01_GA_SDP")
    folder = GLOBAL / "results" / study / name / "full"
    info = read(folder / "run_info.json")
    digest = signature(full)
    if (info["dataset_signature"] != digest or info["settings"]["method"] != method
            or info["settings"]["mode"] != "full"):
        raise ValueError("SDP inputs or method differ from the saved run")
    with (folder / "results.csv").open() as stream:
        scores = {}
        for r in csv.DictReader(stream):
            key = int(r["dimension"]), r["case"], int(r["N"])
            if key in scores:
                raise ValueError(f"Duplicate SDP result: {key}")
            scores[key] = r
    return cases, scores, digest


def saved_heuristic(digest):
    folder = PROJECT / "results/full"
    info = folder / "run_info.json"
    expected = dict(HEURISTIC, dataset_signature=digest, mode="full", seed=SEED, time_limit=None)
    if info.exists():
        settings = read(info)
        if all(settings.get(k) == v for k, v in expected.items()):
            return folder / "solutions"
    return None



def compare(study, *, perfect, mode="test", resume=True):
    if study not in ("compact", "extended") or mode not in ("test", "full"):
        raise ValueError("Invalid study or mode")
    small = study == "compact"
    modules, solvers, _, _, save = implementations()
    if perfect:
        cases, global_count = perfect_inputs(study, mode)
        phase = _load("_qsn_phase", DP / "src/phase_data.py")
        dp = _load("_qsn_dp", DP / "src/optimal.py")
        name = "01_perfect_small" if small else "02_perfect_large"
        methods = ("Exact DP", "Exhaustive-LP" if small else "Proportional-LP")
    else:
        cases, scores, digest = error_inputs(study, mode)
        previous = None if small else saved_heuristic(digest)
        name = "03_minimum_error_small" if small else "04_minimum_error_large"
        methods = ("Exhaustive", "Exhaustive-SDP") if small else ("Heuristic", "GA-SDP")

    root = PROJECT / "results" / name
    output = root / mode
    output.mkdir(parents=True, exist_ok=True)
    saved = sequential_index(cases, perfect) if perfect or small else {}
    rows = []
    for i, (d, directory, case, schedule) in enumerate(cases, 1):
        path = directory / case["file"]
        key = d, phase_key(path)
        k, m, gaps = modules["input_data"].load_phase_input(path)
        if (k, m, d) != (case["K"], case["M"], case["spatial_dimension"]):
            raise ValueError(f"Manifest mismatch: {path}")
        print(f"{mode}: {i}/{len(cases)} | {d}D | {path.name}", flush=True)
        budgets = [None] if perfect else sorted({entry["N"] for entry in schedule})
        if not perfect and budgets != sorted(set(case["sensor_budgets"])):
            raise ValueError(f"Budget mismatch: {path}")
        for n in budgets:
            identity = dict(dimension=d, instance_id=case["instance_id"], case=path.name,
                            field_model=case["field_model"], K=k, M=m, input_sha256=key[1])
            if not perfect:
                identity["N"] = n
            row = dict(identity, sequential_method=methods[0], global_method=methods[1])
            filename = f"{d}d_{path.stem}" + ("" if perfect else f"_n{n}") + ".json"
            target = output / "solutions" / filename
            try:
                if perfect:
                    phases = np.array([gaps[pair] for pair in sorted(gaps)])
                    row.update(global_count(d, case, phases))
                else:
                    g = scores.get((d, path.name, n))
                    if not g or g["status"] not in ("optimal", "heuristic"):
                        raise ValueError("Missing or unsuccessful SDP result")
                    if (int(g["K"]), int(g["M"]), g["field_model"], g["method"]) != (
                        k, m, case["field_model"], "exhaustive_sdp" if small else "ga_sdp"
                    ):
                        raise ValueError("SDP identity mismatch")
                    if not 0 <= float(g["minimum_error"]) <= 1:
                        raise ValueError("Invalid SDP error")
                    row.update(global_error=float(g["minimum_error"]), global_sensor_uses=n)

                seq = None
                resumed = False
                for source in (mode, "full" if mode == "test" else "test"):
                    cache = root / source / "solutions" / filename
                    if (resume or cache != target) and cache.exists():
                        candidate = read(cache)
                        if all(candidate.get(a) == b for a, b in identity.items()):
                            resumed = cache == target
                            seq = candidate
                            break
                if seq is None:
                    seq = saved.get(key if perfect else (*key, n))
                if perfect:
                    if seq is None:
                        thresholds = phase.compute_nijm(k, m, gaps)
                        count, allocation, _ = dp.optimal_perfect_pairwise_sensor_placement(
                            k, m, thresholds
                        )
                        seq = dict(N=count, allocation=allocation, source="computed")
                    row.update(sequential_N=seq["N"])
                else:
                    if seq is None and previous:
                        old = previous / f"{d}d_{path.stem}_n{n}_heuristic.json"
                        if old.exists():
                            prior = read(old)
                            if (prior["status"] == "ok" and prior["method"] == "Heuristic"
                                    and all(prior[a] == b for a, b in identity.items()
                                            if a != "input_sha256")):
                                seq = dict(prior, source="strat-comparison")
                    if seq is None:
                        if small:
                            result = modules["exhaustive_search"].exhaustive_search(k, m, n, gaps)
                        else:
                            seed = crc32(f"{SEED}:{case['instance_id']}:{n}".encode())
                            result = solvers["Heuristic"](k, m, n, gaps, random_seed=seed, **HEURISTIC)
                        seq = dict(minimum_error=result.actual_error, allocation=list(result.allocation),
                                   decision_tree=modules["strategy"].tree_to_dict(result.decision_tree),
                                   source="computed")
                    if (sum(seq["allocation"]) != n or len(seq["allocation"]) != m
                            or min(seq["allocation"]) < 0 or not 0 <= seq["minimum_error"] <= 1):
                        raise ValueError("Invalid sequential solution")
                    rounds, uses = tree_cost(dict(seq, **identity), gaps)
                    row.update(sequential_error=seq["minimum_error"], sequential_rounds=rounds,
                               sequential_sensor_uses=uses, global_rounds=1)
                if not resumed:
                    save(target, dict(seq, **identity))
                row.update(status="ok", source=seq["source"], failure="")
            except (ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
                row.update(status="failed", failure=str(exc))
                print(f"  {case['instance_id']} N={n}: {exc}", flush=True)
            rows.append(row)

    data = pd.DataFrame(rows)
    keys = ["instance_id"] if perfect else ["instance_id", "N"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate comparison records")
    data.to_csv(output / "results.csv", index=False)
    matched = data[data.status == "ok"]
    print(f"Matched {len(matched):,}/{len(data):,} | Missing or failed: {len(data)-len(matched):,}")
    return matched, output


def plot(data, output):
    if data.empty:
        raise ValueError("No matched results. See results.csv.")
    if "N" in data:
        panels = [
            ("N", "error", "Sensor budget ($N$)", "Mean discrimination error"),
            ("N", "sensor_uses", "Sensor budget ($N$)", "Mean sensor uses"),
        ]
    else:
        panels = [
            ("K", "N", "Number of fields ($K$)", "Mean sensor count"),
            ("M", "N", "Number of locations ($M$)", "Mean sensor count"),
        ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (x, metric, xlabel, ylabel) in zip(axes, panels):
        columns = [f"sequential_{metric}", f"global_{metric}"]
        means = data.groupby(x)[columns].mean()
        for strategy, style, color in [
            ("sequential", "o-", "#4477AA"),
            ("global", "--" if metric == "sensor_uses" else "s--", "#D55E00"),
        ]:
            ax.plot(
                means.index, means[f"{strategy}_{metric}"], style, color=color,
                mfc="white", ms=4, label=data.iloc[0][f"{strategy}_method"],
            )
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if len(means) <= 10:
            ax.set_xticks(means.index)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(output / "comparison.pdf", bbox_inches="tight")
    plt.show()
