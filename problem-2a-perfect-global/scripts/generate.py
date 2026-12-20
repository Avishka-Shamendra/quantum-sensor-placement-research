"""Generate a seeded compact or extended field study."""

import argparse
import json
import sys
from itertools import count, product
from math import ceil, pi
from tempfile import TemporaryDirectory
from pathlib import Path
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]
PROBLEM_2B = ROOT.parent / "problem-2b-min-error-global"
sys.path.insert(0, str(PROBLEM_2B / "scripts"))
from generate_benchmarks import draw, fields, source_values, write_input, MINIMUM_PHASE_GAP


def cell(study, dim, model, k, m, max_ub):
    if study == "compact":
        accepted = 0
        for attempt in count(1):
            if attempt % 100_000 == 0:
                print(
                    f"{dim}D {model} K={k} M={m}: {accepted} accepted in {attempt - 1:,} draws",
                    flush=True,
                )
            rows, meta = draw(study, dim, model, k, m, 20261014, attempt)
            if meta["min_best_pair_phase_gap"] < MINIMUM_PHASE_GAP:
                continue
            upper = sum(ceil(pi / gap) for gap in fields.best_pair_phase_gaps(rows).values())
            if upper <= max_ub:
                meta["N_UB"] = upper
                accepted += 1
                yield rows, meta
    else:
        seed = {1: 20260912, 2: 20260913}[dim] + crc32(f"benchmark_{dim}d".encode())
        base = (seed << 32) + crc32(f"{model}:{dim}:{k}:{m}".encode())
        for i in range(25):
            rows, meta = fields.generate_case(model, dim, k, m, seed=base + i * 1_000_003)
            meta["field_values"] = source_values(meta)
            yield rows, meta


def generate(study, dim, output, max_ub):
    directory = output / f"{dim}d"
    directory.mkdir(parents=True, exist_ok=True)
    levels, count = ((2, 3, 4), 20) if study == "compact" else ((2, 4, 6, 8), 25)
    cases, rates = [], []
    for model, k, m in product(sorted(fields.FIELD_MODELS), levels, levels):
        draws = cell(study, dim, model, k, m, max_ub)
        for rep in range(1, count + 1):
            rows, meta = next(draws)
            path = directory / f"{model}_k{k}_m{m}_{rep:02d}.csv"
            write_input(path, rows)
            if study == "extended" and k >= 4 and rep <= 10:
                # Original benchmark CSVs use LF line endings.
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
            name = path.stem if study == "compact" else path.name
            meta.update(
                file=path.name, instance_id=f"{study}_{dim}d_{name}", replicate=rep, dataset=study
            )
            cases.append(meta)
        if study == "compact":
            attempts = meta["generation_attempt"]
            rates.append(
                dict(model=model, K=k, M=m, draws=attempts, accepted=count, rate=count / attempts)
            )
            print(
                f"{dim}D {model} K={k} M={m}: {count}/{attempts:,} ({count / attempts:.5%})",
                flush=True,
            )
    manifest = dict(cases=cases)
    if rates:
        manifest.update(max_n_ub=max_ub, acceptance=rates)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return rates


def verify(directory):
    reference = PROBLEM_2B / directory.relative_to(ROOT)

    def read(folder):
        cases = json.loads((folder / "manifest.json").read_text())["cases"]
        return {case["file"]: case for case in cases}

    actual, expected = read(directory), read(reference)
    if list(actual) != list(expected):
        raise ValueError(f"Case list mismatch in {directory}")
    for name, case in actual.items():
        for key in (
            "instance_id",
            "K",
            "M",
            "field_model",
            "replicate",
            "spatial_dimension",
            "generation_seed",
            "generation_attempt",
            "sensor_locations",
            "phase_scale_c",
            "field_values",
            "field_parameters",
        ):
            if case[key] != expected[name][key]:
                raise ValueError(f"{directory / name}: {key} mismatch")
        if (directory / name).read_bytes() != (reference / name).read_bytes():
            raise ValueError(f"{directory / name}: CSV mismatch")
    print(f"{directory.relative_to(ROOT)}: {len(actual)} matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("compact", "extended"), default="compact")
    parser.add_argument(
        "--max-n-ub", type=int, default=60, help="Compact constructive sensor bound (default: 60)"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify", action="store_true", help="Compare extended inputs with Problem 2B"
    )
    args = parser.parse_args()
    if args.study == "compact" and args.max_n_ub < 18:
        parser.error("Four Gaussian fields require at least 3 sensors per pair, hence N_UB >= 18.")
    if args.verify and args.study != "extended":
        parser.error("Only the extended study matches Problem 2B after compact resampling.")
    target = ROOT / "inputs" / args.study
    if target.exists() and not args.overwrite:
        parser.error(f"{target} exists. Pass --overwrite to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / args.study
        rates = []
        for dim in (1, 2):
            rates.extend(generate(args.study, dim, staged, args.max_n_ub))
        if target.exists():
            target.rename(Path(temp) / "previous")
        try:
            staged.rename(target)
        except OSError:
            if (Path(temp) / "previous").exists():
                (Path(temp) / "previous").rename(target)
            raise
    if rates:
        accepted = sum(row["accepted"] for row in rates)
        draws = sum(row["draws"] for row in rates)
        print(f"Compact acceptance: {accepted:,}/{draws:,} ({accepted / draws:.5%})")
    if args.verify:
        for dim in (1, 2):
            verify(target / f"{dim}d")
