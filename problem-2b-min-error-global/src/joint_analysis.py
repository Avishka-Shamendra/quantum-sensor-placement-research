"""Resumable joint experiments using the exhaustive study's cases and budgets."""

import hashlib
import json
from pathlib import Path
from .analysis import ROOT, experiment_cases


def run_signature(settings, selected, modules):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in modules:
        digest.update((ROOT / "src" / f"{name}.py").read_bytes())
    for dimension, directory, case, schedule in selected:
        digest.update(json.dumps([dimension, case, schedule], sort_keys=True).encode())
        digest.update((directory / case["file"]).read_bytes())
    return digest.hexdigest()


def run_joint_analysis(mode, *, resume, seed, ga, sdp, run_name, dataset_root=None, output=None):
    from .compact_analysis import run_compact

    return run_compact(
        "ga_sdp",
        mode,
        resume=resume,
        seed=seed,
        ga=ga,
        sdp=sdp,
        run_name=run_name,
        dataset_root=dataset_root,
        output=output,
    )


def load_baseline(output, mode, dataset_root=None):
    output = Path(output)
    if not (output / "run_info.json").exists():
        return []
    info = json.loads((output / "run_info.json").read_text())
    if info["settings"]["mode"] != mode:
        raise ValueError("Baseline mode differs")
    from .compact_analysis import source_modules, dataset_signature

    modules = (
        source_modules("exhaustive_sdp")
        if info.get("format") == "compact-v1"
        else ("analysis", "dataset", "input_data", "sdp", "search")
    )
    signature = run_signature(info["settings"], experiment_cases(mode, dataset_root), modules)
    if info.get("format") == "compact-v2":
        signature = dataset_signature(experiment_cases(mode, dataset_root))
    if signature != info.get("dataset_signature", info.get("signature")):
        raise ValueError(
            "Baseline provenance differs from the current datasets or exhaustive implementation"
        )
    checkpoints = sorted(
        (
            output
            / ("solutions" if info.get("format") in ("compact-v1", "compact-v2") else "checkpoints")
        ).glob("*.json")
    )
    if checkpoints:
        return [json.loads(path.read_text()) for path in checkpoints]
    records = output / "records.jsonl"
    return (
        [json.loads(line) for line in records.read_text().splitlines() if line]
        if records.exists()
        else []
    )
