"""Import original methods without sharing their generic module names."""

from functools import lru_cache
from importlib import import_module, util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[1]
GLOBAL = ROOT / "problem-2b-min-error-global"
SEQUENTIAL_METHODS = ("Heuristic", "Greedy", "Uniform", "Random")
GLOBAL_FOLDERS = dict(ga_sdp="01_GA_SDP", sa_sdp="02_SA_SDP", random_sdp="03_Random_SDP")


def _load(name, path, package=False):
    spec = util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None
    )
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def implementations():
    names = (
        "input_data",
        "actual_error",
        "strategy",
        "exhaustive_search",
        "baselines",
        "heuristic",
        "greedy",
        "uniform",
        "random_baseline",
    )
    previous = {name: sys.modules.get(name) for name in names}
    modules = {}
    try:
        for name in names:
            modules[name] = _load(
                f"_qsn_seq_{name}", ROOT / "problem-1b-min-error-sequential/src" / f"{name}.py"
            )
            sys.modules[name] = modules[name]
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    _load("_qsn_global", GLOBAL / "src/__init__.py", package=True)
    extended = import_module("_qsn_global.extended_analysis")
    compact = import_module("_qsn_global.compact_analysis")
    solvers = dict(
        zip(
            SEQUENTIAL_METHODS,
            (
                modules["heuristic"].heuristic,
                modules["greedy"].greedy,
                modules["uniform"].uniform,
                modules["random_baseline"].random_baseline,
            ),
        )
    )
    return (
        modules,
        solvers,
        extended.experiment_cases,
        compact.dataset_signature,
        compact.atomic_json,
    )
