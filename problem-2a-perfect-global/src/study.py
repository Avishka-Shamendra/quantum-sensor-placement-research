"""Run and resume one study from its signed phase inputs."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pandas as pd

from .lp import bounds, evaluate
from .search import search

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "problem-2b-min-error-global" / "src"))
from dataset import select_cases
from input_data import load_phase_input


def compact_dataset_id():
    digest = sha256()
    for dim in ("1d", "2d"):
        directory = ROOT / "inputs/compact" / dim
        manifest = (directory / "manifest.json").read_bytes()
        digest.update(sha256(manifest).digest())
        for case in json.loads(manifest)["cases"]:
            digest.update(sha256((directory / case["file"]).read_bytes()).digest())
    return digest.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def solve(path, case, method, config, cache, journal):
    _, r = load_phase_input(path)
    b = json.loads(cache.read_text()) if cache.exists() else None
    if b is None or b.get("dataset_id") != config.get("dataset_id"):
        b = bounds(r, case["K"], config["lp"]["tolerance"])
        if "dataset_id" in config:
            b["dataset_id"] = config["dataset_id"]
        save(cache, b)
    if b["product_input"]["residual"] > config["lp"]["tolerance"]:
        raise ValueError("Product residual exceeds the configured tolerance")
    trials = []
    if journal.exists():
        with journal.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                trials.append(json.loads(line))
    index = 0
    if trials and method == "exhaustive":
        print(
            f"  Replaying {len(trials):,} saved decisions through N={sum(trials[-1]['allocation'])}",
            flush=True,
        )
    prior = trials[-1]["elapsed"] if trials else 0.0
    start = perf_counter()

    def test(n):
        nonlocal index
        if index == len(trials):
            entry = evaluate(r, n, method == "greedy", **config["lp"])
            entry["elapsed"] = prior + perf_counter() - start
            with journal.open("a") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            trials.append(entry)
        entry = trials[index]
        if entry["allocation"] != n:
            raise ValueError("Checkpoint sequence mismatch")
        index += 1
        return entry

    result = search(method, r, b, config["cap"], test, config["lp"]["tolerance"])
    elapsed = prior + perf_counter() - start
    solution = result.pop("solution")
    if solution:
        result.update(
            allocation=solution["allocation"],
            input_state=solution["state"],
            residual=solution["state"]["residual"],
        )
    for entry in trials:
        entry.pop("state", None)
    return dict(
        **result,
        **{k: b[k] for k in ("L", "U", "lower", "upper", "bound_seconds")},
        runtime_seconds=elapsed + b["bound_seconds"],
        trials=trials,
        full_lps=sum(len(t["solves"]) for t in trials if t["full"]),
        restricted_lps=sum(len(t["solves"]) for t in trials if not t["full"]),
        status="solved" if solution else "infeasible" if result["complete"] else "unresolved",
    )


def run(study, method, mode, resume, cap, lp):
    if method not in ("exhaustive", "greedy", "proportional"):
        raise ValueError("Unknown method")
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError("Use a nonnegative integer cap or None")
    if lp["attempts"] < 1 or not 0 < lp["solver_tol"] <= lp["tolerance"] < 1:
        raise ValueError("Invalid LP settings")
    if method == "exhaustive" and lp["sample_size"] is not None:
        raise ValueError("Exhaustive-LP requires full tests")
    cases = []
    for dim in ("1d", "2d"):
        directory = ROOT / "inputs" / study / dim
        manifest = json.loads((directory / "manifest.json").read_text())
        cases.extend((directory, c) for c in select_cases(manifest, study, mode))
    root = ROOT / "results" / study
    output = root / method / mode
    output.mkdir(parents=True, exist_ok=True)
    config = dict(study=study, method=method, mode=mode, cap=cap, lp=lp)
    settings = output / "settings.json"
    if study == "compact":
        config["dataset_id"] = compact_dataset_id()
        if resume and any(output.iterdir()):
            previous = json.loads(settings.read_text()) if settings.exists() else {}
            if previous.get("dataset_id") != config["dataset_id"]:
                raise ValueError(
                    "Compact inputs changed or are unverified. Use RESUME = False for a fresh run."
                )
    if resume and settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError("Settings changed. Use RESUME = False to replace this run.")
    if not resume:
        for pattern in (f"{study}_*.json", f"{study}_*.jsonl", "summary.csv"):
            for old in output.glob(pattern):
                old.unlink()
    save(settings, config)
    saved = sum((output / f"{case['instance_id']}.json").exists() for _, case in cases)
    if saved:
        print(
            f"Resuming with {saved:,} saved results. Only unfinished instances will run.",
            flush=True,
        )
    rows = []
    for i, (directory, case) in enumerate(cases, 1):
        key = case["instance_id"]
        target = output / f"{key}.json"
        journal = output / f"{key}.jsonl"
        cache = root / "bounds" / f"{key}.json"
        if target.exists():
            record = json.loads(target.read_text())
        else:
            print(
                f"{mode}: {i}/{len(cases)} | {directory.name.upper()} | {case['file']}", flush=True
            )
            record = dict(
                instance_id=key,
                dimension=directory.name,
                K=case["K"],
                M=case["M"],
                field_model=case["field_model"],
                method=method,
                cap=cap,
            )
            try:
                record.update(solve(directory / case["file"], case, method, config, cache, journal))
            except (RuntimeError, ValueError, MemoryError) as exc:
                record.update(
                    status="failed",
                    complete=False,
                    numerical_optimum=False,
                    termination=str(exc),
                    N=None,
                    runtime_seconds=None,
                )
            save(target, record)
            if record["status"] in ("failed", "unresolved"):
                print(f"  {record['status']}: {record['termination']}", flush=True)
        journal.unlink(missing_ok=True)
        rows.append({k: v for k, v in record.items() if not isinstance(v, (list, dict))})
    table = pd.DataFrame(rows)
    table[["N", "runtime_seconds"]] = table[["N", "runtime_seconds"]].astype(float)
    table.to_csv(output / "summary.csv", index=False)
    return table


def summary(table):
    return table.groupby("dimension").agg(
        instances=("status", "size"),
        solved=("N", "count"),
        success=("N", lambda n: n.notna().mean()),
        incomplete=("complete", lambda x: (~x).sum()),
        mean_sensors=("N", "mean"),
        mean_seconds=("runtime_seconds", "mean"),
    )


def compare(study, mode):
    methods = ["greedy", "proportional"]
    if study == "compact":
        methods.insert(0, "exhaustive")
        dataset_id = compact_dataset_id()
    frames = []
    configs = []
    for method in methods:
        folder = ROOT / "results" / study / method / mode
        configs.append(json.loads((folder / "settings.json").read_text()))
        if study == "compact" and configs[-1].get("dataset_id") != dataset_id:
            raise ValueError(f"{method} results do not match the current compact inputs.")
        frames.append(
            pd.read_csv(folder / "summary.csv").set_index("instance_id", verify_integrity=True)
        )
    if any(c["cap"] != configs[0]["cap"] for c in configs):
        raise ValueError("Sensor caps differ across methods")
    counts = pd.concat([f.N for f in frames], axis=1, keys=methods)
    matched = counts.dropna()
    rows = []
    for method, frame in zip(methods, frames):
        if not frame.index.equals(counts.index):
            raise ValueError("Study instances differ across methods")
        gap = None
        if study == "compact":
            exact = frames[0].numerical_optimum.eq(True)
            ref = matched.loc[exact.reindex(matched.index), "exhaustive"]
            gap = 100 * (matched.loc[ref.index, method] - ref) / ref
        for dim, group in frame.groupby("dimension"):
            ids = group.index.intersection(matched.index)
            row = dict(
                method=method,
                dimension=dim,
                instances=len(group),
                success=group.N.notna().mean(),
                matched=len(ids),
                mean_sensors=group.loc[ids, "N"].mean(),
                mean_seconds=group.loc[ids, "runtime_seconds"].mean(),
            )
            if gap is not None:
                row.update(
                    reference_count=gap.reindex(ids).count(), mean_gap_pct=gap.reindex(ids).mean()
                )
            rows.append(row)
    return pd.DataFrame(rows)
