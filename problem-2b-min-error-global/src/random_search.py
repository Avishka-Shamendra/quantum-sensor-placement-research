"""One random allocation and sparse excitation set, with one Gram-SDP optimization."""

import hashlib
import json
from math import prod
from pathlib import Path
from time import perf_counter
import numpy as np
from .gram_sdp import FORMULATION, SDPEvaluationError
from .joint_search import atomic_json, canonical_set, solve_excitation_set

BASELINE = "single_random_sparse_allocation_v1"


def sample_excitation_set(allocation, K, rng):
    sizes = [n + 1 for n in allocation]
    total = prod(sizes)
    count = min(total, K * (K - 1) + 1)
    # Floyd sampling uses O(count) memory, without constructing the sector grid.
    indices = set()
    for end in range(total - count, total):
        index = int(rng.integers(end + 1))
        indices.add(end if index in indices else index)
    sectors = []
    for index in sorted(indices):
        vector = []
        for size in reversed(sizes):
            index, coordinate = divmod(index, size)
            vector.append(coordinate)
        sectors.append(vector[::-1])
    return canonical_set(sectors).tolist()


def random_search(fields, N, *, c, seed, sdp, checkpoint=None, resume=True):
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 2 or min(fields.shape) < 1 or not np.isfinite(fields).all():
        raise ValueError("Invalid fields")
    if type(N) is not int or N < 0 or not np.isfinite(c) or c <= 0:
        raise ValueError("Invalid budget or sensing scale")
    signature = hashlib.sha256(
        json.dumps(
            dict(
                method="random_sdp",
                baseline=BASELINE,
                formulation=FORMULATION,
                fields=fields.tolist(),
                N=N,
                c=c,
                seed=seed,
                sdp=sdp,
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    rng = np.random.default_rng(seed)
    if checkpoint is not None and Path(checkpoint).exists():
        if not resume:
            raise FileExistsError(
                "Checkpoint exists; enable resume or choose another output directory"
            )
        state = json.loads(Path(checkpoint).read_text())
        if state["signature"] != signature:
            raise ValueError("Checkpoint configuration or Random-SDP baseline differs")
    else:
        allocation = rng.multinomial(N, rng.dirichlet(np.ones(fields.shape[1]))).tolist()
        sectors = sample_excitation_set(allocation, fields.shape[0], rng)
        state = dict(
            signature=signature,
            allocation=allocation,
            excitation_set=sectors,
            runtime_seconds=0.0,
            complete=False,
        )
    if state["complete"]:
        return state["result"]
    started = perf_counter()
    if checkpoint is not None:
        atomic_json(checkpoint, state)
    try:
        result = solve_excitation_set(fields, state["excitation_set"], N, c=c, **sdp)
        result["allocation"] = state["allocation"]
    except SDPEvaluationError as error:
        result = dict(
            allocation=state["allocation"],
            excitation_set=state["excitation_set"],
            status="failed",
            solver_calls=error.solver_calls,
            failed_candidates=[
                dict(
                    allocation=state["allocation"],
                    excitation_set=state["excitation_set"],
                    status="failed",
                    error=str(error),
                )
            ],
        )
    else:
        result.update(status="heuristic", failed_candidates=[])
    runtime = state["runtime_seconds"] + perf_counter() - started
    success = result["status"] != "failed"
    calls = result["solver_calls"]
    result.update(
        formulation=FORMULATION,
        baseline=BASELINE,
        seed=seed,
        runtime_seconds=runtime,
        sdp_evaluations=calls,
        candidate_evaluations=1,
        successful_evaluations=int(success),
        failed_evaluations=int(not success),
        solver_retries=calls - 1,
        iterations=1,
        stop_reason="single_allocation",
        convergence_history=[
            dict(
                iteration=1,
                minimum_error=result.get("minimum_error"),
                candidate_evaluations=1,
                sdp_evaluations=calls,
                runtime_seconds=runtime,
            )
        ],
    )
    state.update(result=result, runtime_seconds=runtime, complete=True)
    if checkpoint is not None:
        atomic_json(checkpoint, state)
    return result
