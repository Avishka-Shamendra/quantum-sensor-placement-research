"""SA experiments on the shared compact study and read-only GA loading."""

import json
from pathlib import Path
from .analysis import experiment_cases
from .joint_analysis import run_signature


def run_sa_analysis(mode, *, resume, seed, sa, sdp, run_name, dataset_root=None, output=None):
    from .compact_analysis import run_compact

    return run_compact(
        "sa_sdp",
        mode,
        resume=resume,
        seed=seed,
        sa=sa,
        sdp=sdp,
        run_name=run_name,
        dataset_root=dataset_root,
        output=output,
    )


def load_ga_results(root, mode, *, run_name="default", run_directory=None, dataset_root=None):
    if run_directory is None and (Path(root) / mode / "run_info.json").exists():
        run_directory = Path(root) / mode
    if run_directory is None:
        candidates = sorted((Path(root) / mode / run_name).glob("*/run_info.json"))
        if not candidates:
            print("No GA run is available for the selected mode and run name.")
            return []
        if len(candidates) != 1:
            paths = "\n".join(str(p.parent) for p in candidates)
            raise ValueError(
                f"Select GA_RUN_DIRECTORY explicitly; multiple runs are available:\n{paths}"
            )
        output = candidates[0].parent
    else:
        output = Path(run_directory)
    info = json.loads((output / "run_info.json").read_text())
    if info["settings"]["mode"] != mode:
        raise ValueError("GA mode differs")
    from .compact_analysis import source_modules, dataset_signature

    modules = (
        source_modules("ga_sdp")
        if info.get("format") == "compact-v1"
        else (
            "joint_analysis",
            "joint_search",
            "analysis",
            "sdp",
            "dataset",
            "input_data",
            "normalization",
        )
    )
    signature = run_signature(info["settings"], experiment_cases(mode, dataset_root), modules)
    if info.get("format") == "compact-v2":
        signature = dataset_signature(experiment_cases(mode, dataset_root))
    if signature != info.get("dataset_signature", info.get("signature")):
        raise ValueError("GA provenance differs from the current datasets or implementation")
    solutions = sorted((output / "solutions").glob("*.json"))
    if solutions:
        rows = [json.loads(path.read_text()) for path in solutions]
    else:
        records = output / "records.jsonl"
        rows = (
            [json.loads(line) for line in records.read_text().splitlines() if line]
            if records.exists()
            else []
        )
    if any(row["method"] != "ga_sdp" for row in rows):
        raise ValueError("Expected GA-SDP records")
    print(f"GA comparison run: {output} ({len(rows):,} completed instance/budget pairs)")
    return rows
