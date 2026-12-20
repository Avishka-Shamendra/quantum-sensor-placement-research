"""Genetic search over feasible sparse excitation sets."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .gram_sdp import solve_gram_phases, FORMULATION, SDPEvaluationError


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(path)


def canonical_set(sectors):
    w = np.asarray(sectors)
    if w.ndim != 2 or min(w.shape) < 1 or not np.issubdtype(w.dtype, np.integer):
        raise ValueError("Excitations must be a nonempty integer matrix")
    return np.unique(w - w.min(axis=0), axis=0)


def validate_set(sectors, N, K, M):
    w = np.asarray(sectors)
    if (
        w.ndim != 2
        or w.shape[1] != M
        or not 1 <= len(w) <= K * (K - 1) + 1
        or not np.issubdtype(w.dtype, np.integer)
        or np.any(w < 0)
        or np.any(w.min(axis=0) != 0)
        or w.max(axis=0).sum() > N
        or len(np.unique(w, axis=0)) != len(w)
    ):
        raise ValueError("Infeasible excitation set")
    return w


def solve_excitation_set(fields, sectors, N, *, c=1.0, **settings):
    fields = np.asarray(fields, dtype=float)
    if (
        fields.ndim != 2
        or min(fields.shape) < 1
        or not np.isfinite(fields).all()
        or c <= 0
        or not np.isfinite(c)
    ):
        raise ValueError("Expected finite K by M fields and positive sensing scale")
    if type(N) is not int or N < 0:
        raise ValueError("Expected nonnegative integer budget")
    w = validate_set(sectors, N, *fields.shape)
    result = solve_gram_phases(np.exp(1j * c * fields @ w.T), **settings)
    minimum = w.max(axis=0)
    allocation = minimum.copy()
    allocation[0] += N - int(minimum.sum())
    povm = np.asarray(result.pop("povm"))
    result.pop("gram_matrices")
    result.pop("gram_matrix")
    result["p"] = result["p"].tolist()
    result.update(
        excitation_set=w.tolist(),
        minimum_allocation=minimum.tolist(),
        allocation=allocation.tolist(),
        unused_sensors=N - int(minimum.sum()),
        povm_real=povm.real.tolist(),
        povm_imag=povm.imag.tolist(),
    )
    return result


def repair(sectors, N, L, rng):
    w = canonical_set(sectors)
    if len(w) > L:
        w = canonical_set(w[rng.choice(len(w), L, replace=False)])
    while w.max(axis=0).sum() > N:
        m = int(rng.choice(np.flatnonzero(w.max(axis=0))))
        w[:, m] = np.minimum(w[:, m], w[:, m].max() - 1)
        w = canonical_set(w)
    return w.tolist()


def random_set(N, M, L, rng):
    allocation = rng.multinomial(N, rng.dirichlet(np.ones(M)))
    size = int(rng.integers(1, L + 1))
    return canonical_set(rng.integers(0, allocation + 1, size=(size, M))).tolist()


def offspring(a, b, N, L, rng, settings):
    w = np.asarray(a, dtype=int).copy()
    if rng.random() < settings["crossover_rate"]:
        pool = np.concatenate((w, np.asarray(b, dtype=int)))
        size = int(rng.integers(1, min(L, len(pool)) + 1))
        w = pool[rng.choice(len(pool), size, replace=False)]
    if rng.random() < settings["mutation_rate"]:
        action = int(rng.integers(4))
        if action == 0:
            i, m = int(rng.integers(len(w))), int(rng.integers(w.shape[1]))
            w[i, m] += int(rng.choice([-1, 1]))
        elif action == 1 and len(w) < L:
            w = np.vstack((w, rng.integers(0, N + 1, size=w.shape[1])))
        elif action == 2 and len(w) > 1:
            w = np.delete(w, int(rng.integers(len(w))), axis=0)
        else:
            w[int(rng.integers(len(w)))] = rng.integers(0, N + 1, size=w.shape[1])
    return repair(w, N, L, rng)


def set_key(w):
    return json.dumps(w, separators=(",", ":"))


def compact_checkpoint(state):
    if "best_solution" not in state:
        valid = [key for key, result in state["cache"].items() if result.get("status") != "failed"]
        state["best_key"] = (
            min(valid, key=lambda key: state["cache"][key]["minimum_error"]) if valid else None
        )
        best = state["cache"].get(state["best_key"], {})
        state["best_solution"] = {
            key: value for key, value in best.items() if not key.startswith("gram_")
        }
        state["cache"] = {
            key: dict(
                status="failed" if result.get("status") == "failed" else "success",
                minimum_error=result.get("minimum_error"),
            )
            for key, result in state["cache"].items()
        }


def evaluate_candidate(state, key, fields, N, c, sdp, budget):
    if key not in state["cache"]:
        settings = dict(sdp)
        if budget is not None:
            settings["attempts"] = min(sdp.get("attempts", 3), budget - state["sdp_evaluations"])
            if settings["attempts"] <= 0:
                raise RuntimeError("SDP budget exhausted")
        try:
            result = solve_excitation_set(fields, json.loads(key), N, c=c, **settings)
        except SDPEvaluationError as error:
            result = dict(status="failed", solver_calls=error.solver_calls)
        success = result.get("status") != "failed"
        if success and (
            state["best_key"] is None
            or result["minimum_error"] < state["cache"][state["best_key"]]["minimum_error"]
        ):
            state["best_key"], state["best_solution"] = key, result
        state["cache"][key] = dict(
            status="success" if success else "failed", minimum_error=result.get("minimum_error")
        )
        state["candidate_evaluations"] += 1
        state["sdp_evaluations"] += result["solver_calls"]
    return state["cache"][key]


def evaluation_summary(state):
    failed = [
        dict(excitation_set=json.loads(key), **result)
        for key, result in state["cache"].items()
        if result.get("status") == "failed"
    ]
    return dict(
        successful_evaluations=state["candidate_evaluations"] - len(failed),
        failed_evaluations=len(failed),
        failed_candidates=failed,
        solver_retries=state["sdp_evaluations"] - state["candidate_evaluations"],
    )


def validate_ga(settings):
    for name in ("population_size", "generations", "elite_count", "tournament_size", "patience"):
        if type(settings[name]) is not int or settings[name] < (0 if name == "patience" else 1):
            raise ValueError(f"Invalid {name}")
    if not 1 <= settings["elite_count"] < settings["population_size"]:
        raise ValueError("Require 1 <= elite_count < population_size")
    if settings["tournament_size"] > settings["population_size"]:
        raise ValueError("Tournament exceeds population")
    for name in ("crossover_rate", "mutation_rate", "immigrant_rate"):
        if not 0 <= settings[name] <= 1:
            raise ValueError(f"Invalid {name}")
    if settings["improvement_tolerance"] < 0:
        raise ValueError("Negative improvement tolerance")


def genetic_search(
    fields, N, *, c, seed, ga, sdp, checkpoint=None, resume=True, max_sdp_evaluations=None
):
    validate_ga(ga)
    if max_sdp_evaluations is not None and (
        type(max_sdp_evaluations) is not int or max_sdp_evaluations < 1
    ):
        raise ValueError("SDP budget must be a positive integer")
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 2 or min(fields.shape) < 1 or not np.isfinite(fields).all():
        raise ValueError("Invalid fields")
    if type(N) is not int or N < 0:
        raise ValueError("Invalid budget")
    K, M = fields.shape
    L = K * (K - 1) + 1
    signature = hashlib.sha256(
        json.dumps(
            dict(
                formulation=FORMULATION,
                fields=fields.tolist(),
                N=N,
                c=c,
                seed=seed,
                ga=ga,
                sdp=sdp,
                max_sdp_evaluations=max_sdp_evaluations,
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    rng = np.random.default_rng(seed)
    if checkpoint is not None and Path(checkpoint).exists():
        if not resume:
            raise FileExistsError("Checkpoint exists; resume or choose another run name")
        state = json.loads(Path(checkpoint).read_text())
        if state["signature"] != signature:
            raise ValueError("Checkpoint configuration differs")
        rng.bit_generator.state = state["rng_state"]
    else:
        population = [random_set(N, M, L, rng) for _ in range(ga["population_size"])]
        state = dict(
            signature=signature,
            population=population,
            generation=0,
            cache={},
            history=[],
            sdp_evaluations=0,
            candidate_evaluations=0,
            runtime_seconds=0.0,
            best_key=None,
            stall=0,
            anchor_error=None,
            complete=False,
            stop_reason=None,
        )
    compact_checkpoint(state)
    started = perf_counter()

    def save():
        nonlocal started
        now = perf_counter()
        state["runtime_seconds"] += now - started
        state["rng_state"] = rng.bit_generator.state
        if checkpoint is not None:
            atomic_json(checkpoint, state)
        started = perf_counter()

    while not state["complete"]:
        for w in state["population"]:
            key = set_key(w)
            if key in state["cache"]:
                continue
            if max_sdp_evaluations is not None and state["sdp_evaluations"] >= max_sdp_evaluations:
                state["complete"], state["stop_reason"] = True, "sdp_budget"
                break
            evaluate_candidate(state, key, fields, N, c, sdp, max_sdp_evaluations)
        fitness = lambda w: state["cache"][set_key(w)]["minimum_error"]
        population = sorted(
            (
                w
                for w in state["population"]
                if set_key(w) in state["cache"]
                and state["cache"][set_key(w)].get("status") != "failed"
            ),
            key=fitness,
        )
        best = (
            state["cache"][state["best_key"]]["minimum_error"]
            if state["best_key"] is not None
            else None
        )
        if best is not None and (
            state["anchor_error"] is None
            or state["anchor_error"] - best > ga["improvement_tolerance"]
        ):
            state["anchor_error"], state["stall"] = best, 0
        else:
            state["stall"] += 1
        state["history"].append(
            dict(
                generation=state["generation"],
                minimum_error=best,
                mean_error=float(np.mean([fitness(w) for w in population])) if population else None,
                candidate_evaluations=state["candidate_evaluations"],
                sdp_evaluations=state["sdp_evaluations"],
                runtime_seconds=state["runtime_seconds"] + perf_counter() - started,
            )
        )
        state["generation"] += 1
        state["complete"] = (
            state["complete"]
            or state["generation"] >= ga["generations"]
            or (ga["patience"] > 0 and state["stall"] >= ga["patience"])
        )
        if state["complete"] and state["stop_reason"] is None:
            state["stop_reason"] = (
                "generations" if state["generation"] >= ga["generations"] else "patience"
            )
        if not state["complete"]:

            def select():
                indices = rng.choice(
                    len(population), min(len(population), ga["tournament_size"]), replace=False
                )
                return min((population[i] for i in indices), key=fitness)

            next_population = population[: ga["elite_count"]]
            while len(next_population) < ga["population_size"]:
                if not population or rng.random() < ga["immigrant_rate"]:
                    child = random_set(N, M, L, rng)
                else:
                    child = offspring(select(), select(), N, L, rng, ga)
                next_population.append(child)
            state["population"] = next_population
        save()
    best = (
        state["best_solution"] if state["best_key"] is not None else dict(formulation=FORMULATION)
    )
    return dict(
        best,
        seed=seed,
        status="heuristic" if state["best_key"] is not None else "failed",
        runtime_seconds=state["runtime_seconds"],
        sdp_evaluations=state["sdp_evaluations"],
        candidate_evaluations=state["candidate_evaluations"],
        **evaluation_summary(state),
        generations=state["generation"],
        stop_reason=state["stop_reason"],
        convergence_history=state["history"],
    )
