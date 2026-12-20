"""Exhaustive fixed-budget sensor allocation."""

from math import comb
import json
from pathlib import Path
import numpy as np
from .joint_search import atomic_json
from time import perf_counter
from .sdp import solve_allocation


def allocations(N, M):
    if type(N) is not int or type(M) is not int or N < 0 or M < 1:
        raise ValueError("Require integer N >= 0 and M >= 1")
    if M == 1:
        yield (N,)
    else:
        for first in range(N + 1):
            for tail in allocations(N - first, M - 1):
                yield (first, *tail)


def exhaustive_search(fields, N, *, checkpoint=None, resume=True, **settings):
    start = perf_counter()
    state = dict(best=None, lower=1.0, evaluations=0, solver_calls=0, runtime_seconds=0.0)
    identity = dict(fields=np.asarray(fields).tolist(), N=N, settings=settings)
    if checkpoint is not None and Path(checkpoint).exists():
        if not resume:
            raise FileExistsError("Checkpoint exists; resume or use a new run name")
        state = json.loads(Path(checkpoint).read_text())
        if state["identity"] != identity:
            previous = json.loads(json.dumps(state["identity"]))
            old_attempts = previous["settings"].get("attempts", 3)
            new_attempts = settings.get("attempts", 3)
            if new_attempts >= old_attempts:
                previous["settings"]["attempts"] = new_attempts
            if previous != identity:
                raise ValueError("Checkpoint configuration differs")
            state.setdefault("settings_history", []).append(state["identity"]["settings"])
    state["identity"] = identity
    best, lower = state["best"], state["lower"]
    evaluations, solver_calls = state["evaluations"], state["solver_calls"]
    for index, n in enumerate(allocations(N, fields.shape[1])):
        if index < state["evaluations"]:
            continue
        try:
            result = solve_allocation(fields, n, **settings)
        except Exception as error:
            raise RuntimeError(
                f"SDP failed for N={N}, allocation={n}; search is incomplete"
            ) from error
        evaluations += 1
        solver_calls += result["solver_calls"]
        lower = min(lower, result["error_lower_bound"])
        if best is None or result["minimum_error"] < best["minimum_error"]:
            best = dict(result, allocation=list(n))
            best["p"] = result["p"].tolist()
            best["excitation_set"] = result["sectors"].tolist()
            povm = np.asarray(best.pop("povm"))
            best.pop("sectors")
            best.update(povm_real=povm.real.tolist(), povm_imag=povm.imag.tolist())
        now = perf_counter()
        state.update(
            best=best,
            lower=lower,
            evaluations=evaluations,
            solver_calls=solver_calls,
            runtime_seconds=state["runtime_seconds"] + now - start,
        )
        if checkpoint is not None:
            atomic_json(checkpoint, state)
        start = perf_counter()
    assert evaluations == comb(N + fields.shape[1] - 1, fields.shape[1] - 1)
    return dict(
        allocation=best["allocation"],
        minimum_error=best["minimum_error"],
        runtime_seconds=state["runtime_seconds"],
        sdp_evaluations=solver_calls,
        solver_retries=solver_calls - evaluations,
        allocation_count=evaluations,
        error_lower_bound=lower,
        optimality_gap=max(0.0, best["minimum_error"] - lower),
        p=best["p"],
        excitation_set=best["excitation_set"],
        povm_real=best["povm_real"],
        povm_imag=best["povm_imag"],
        sector_dimension=best["sector_dimension"],
        solver=best["solver"],
        sdp_status=best["sdp_status"],
        status="optimal",
    )
