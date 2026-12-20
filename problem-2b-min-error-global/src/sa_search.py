"""Metropolis annealing over feasible sparse excitation sets."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .gram_sdp import FORMULATION
from .joint_search import (
    atomic_json,
    random_set,
    set_key,
    validate_set,
    evaluate_candidate,
    evaluation_summary,
    compact_checkpoint,
)


def validate_sa(settings):
    for name in (
        "initial_temperature",
        "minimum_temperature",
        "cooling_rate",
        "improvement_tolerance",
    ):
        if not np.isfinite(settings[name]):
            raise ValueError(f"Nonfinite {name}")
    if not 0 < settings["minimum_temperature"] <= settings["initial_temperature"]:
        raise ValueError("Require 0 < minimum_temperature <= initial_temperature")
    if not 0 < settings["cooling_rate"] < 1 or settings["improvement_tolerance"] < 0:
        raise ValueError("Invalid cooling rate or improvement tolerance")
    for name in (
        "iterations_per_temperature",
        "max_temperature_levels",
        "max_iterations",
        "max_step",
        "patience_levels",
    ):
        if type(settings[name]) is not int or settings[name] < (
            0 if name == "patience_levels" else 1
        ):
            raise ValueError(f"Invalid {name}")
    weights = np.asarray(settings["neighborhood_weights"], dtype=float)
    if (
        weights.shape != (3,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Require three nonnegative move/toggle/replace weights with positive sum")
    target = settings["target_error"]
    if target is not None and (not np.isfinite(target) or not 0 <= target <= 1):
        raise ValueError("Invalid target error")


def lattice_vector(N, M, rng):
    cuts = np.sort(rng.choice(N + M, M, replace=False))
    return np.diff(np.r_[-1, cuts, N + M])[:-1] - 1


def neighbor(sectors, N, K, rng, settings):
    w = validate_set(sectors, N, K, len(sectors[0])).copy()
    L, M = K * (K - 1) + 1, w.shape[1]
    weights = np.asarray(settings["neighborhood_weights"], dtype=float)
    action = int(rng.choice(3, p=weights / weights.sum()))
    if action == 1:
        vector = lattice_vector(N, M, rng)
        matches = np.flatnonzero(np.all(w == vector, axis=1))
        candidate = np.delete(w, matches[0], axis=0) if len(matches) else np.vstack((w, vector))
    else:
        slot = int(rng.integers(L))
        if slot >= len(w):
            return w.tolist()
        candidate = w.copy()
        if action == 0:
            m = int(rng.integers(M))
            candidate[slot, m] += int(rng.choice([-1, 1])) * int(
                rng.integers(1, settings["max_step"] + 1)
            )
        else:
            candidate[slot] = lattice_vector(N, M, rng)
    try:
        validate_set(candidate, N, K, M)
    except ValueError:
        return w.tolist()
    return np.unique(candidate, axis=0).tolist()


def metropolis_accept(delta, temperature, rng):
    if not np.isfinite(delta) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Require finite objective difference and positive temperature")
    return bool(delta <= 0 or rng.random() < np.exp(-delta / temperature))


def simulated_annealing(
    fields, N, *, c, seed, sa, sdp, checkpoint=None, resume=True, max_sdp_evaluations=None
):
    validate_sa(sa)
    if max_sdp_evaluations is not None and (
        type(max_sdp_evaluations) is not int or max_sdp_evaluations < 1
    ):
        raise ValueError("SDP budget must be a positive integer")
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 2 or min(fields.shape) < 1 or not np.isfinite(fields).all():
        raise ValueError("Invalid fields")
    if type(N) is not int or N < 0 or not np.isfinite(c) or c <= 0:
        raise ValueError("Invalid budget or sensing scale")
    K, M = fields.shape
    signature = hashlib.sha256(
        json.dumps(
            dict(
                formulation=FORMULATION,
                fields=fields.tolist(),
                N=N,
                c=c,
                seed=seed,
                sa=sa,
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
        initial = random_set(N, M, K * (K - 1) + 1, rng)
        state = dict(
            signature=signature,
            current_key=set_key(initial),
            best_key=None,
            cache={},
            history=[],
            pending=None,
            iteration=0,
            level=0,
            level_iteration=0,
            temperature=sa["initial_temperature"],
            stall=0,
            anchor_error=None,
            candidate_evaluations=0,
            sdp_evaluations=0,
            cache_hits=0,
            accepted_moves=0,
            accepted_uphill=0,
            self_proposals=0,
            runtime_seconds=0.0,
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

    def evaluate(key):
        result = evaluate_candidate(state, key, fields, N, c, sdp, max_sdp_evaluations)
        return result.get("minimum_error")

    def best_error():
        return (
            state["cache"][state["best_key"]]["minimum_error"]
            if state["best_key"] is not None
            else None
        )

    def log(temperature, accepted, delta, changed):
        state["history"].append(
            dict(
                iteration=state["iteration"],
                temperature_level=state["level"],
                temperature=temperature,
                current_error=state["cache"][state["current_key"]].get("minimum_error"),
                minimum_error=best_error(),
                accepted=accepted,
                changed=changed,
                delta=delta,
                candidate_evaluations=state["candidate_evaluations"],
                sdp_evaluations=state["sdp_evaluations"],
                cache_hits=state["cache_hits"],
                runtime_seconds=state["runtime_seconds"] + perf_counter() - started,
            )
        )

    def stop():
        best = best_error()
        if best is not None and sa["target_error"] is not None and best <= sa["target_error"]:
            return "target_error"
        if state["iteration"] >= sa["max_iterations"]:
            return "max_iterations"
        if state["level"] >= sa["max_temperature_levels"]:
            return "max_temperature_levels"
        if state["temperature"] < sa["minimum_temperature"]:
            return "minimum_temperature"
        if sa["patience_levels"] > 0 and state["stall"] >= sa["patience_levels"]:
            return "patience_levels"
        return None

    if not state["complete"]:
        if not state["history"]:
            initial_error = evaluate(state["current_key"])
            if initial_error is not None:
                state["best_key"] = state["current_key"]
            state["anchor_error"] = initial_error
            log(state["temperature"], False, 0.0, False)
            state["stop_reason"] = stop()
            state["complete"] = state["stop_reason"] is not None
            if state["complete"]:
                save()
    while not state["complete"]:
        temperature = state["temperature"]
        if state["pending"] is None:
            proposal = (
                neighbor(json.loads(state["current_key"]), N, K, rng, sa)
                if state["best_key"] is not None
                else random_set(N, M, K * (K - 1) + 1, rng)
            )
            key = set_key(proposal)
            state["pending"] = dict(key=key, cached=key in state["cache"])
        key = state["pending"]["key"]
        if (
            key not in state["cache"]
            and max_sdp_evaluations is not None
            and state["sdp_evaluations"] >= max_sdp_evaluations
        ):
            state["pending"] = None
            state["complete"], state["stop_reason"] = True, "sdp_budget"
            save()
            break
        error = evaluate(key)
        current_error = state["cache"][state["current_key"]].get("minimum_error")
        delta = error - current_error if error is not None and current_error is not None else None
        changed = key != state["current_key"]
        accepted = error is not None and (
            current_error is None or metropolis_accept(delta, temperature, rng)
        )
        state["cache_hits"] += int(state["pending"]["cached"])
        state["self_proposals"] += int(not changed)
        if accepted:
            state["current_key"] = key
            state["accepted_moves"] += int(changed)
            state["accepted_uphill"] += int(delta is not None and delta > 0)
        state["iteration"] += 1
        state["level_iteration"] += 1
        log(temperature, accepted, delta, changed)
        if state["level_iteration"] == sa["iterations_per_temperature"]:
            best = best_error()
            if best is not None and (
                state["anchor_error"] is None
                or state["anchor_error"] - best > sa["improvement_tolerance"]
            ):
                state["anchor_error"], state["stall"] = best, 0
            else:
                state["stall"] += 1
            state["level"] += 1
            state["level_iteration"] = 0
            state["temperature"] *= sa["cooling_rate"]
        state["pending"] = None
        state["stop_reason"] = stop()
        state["complete"] = state["stop_reason"] is not None
        if state["iteration"] % 10 == 0 or state["complete"]:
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
        iterations=state["iteration"],
        temperature_levels=state["level"],
        final_temperature=state["temperature"],
        stop_reason=state["stop_reason"],
        cache_hits=state["cache_hits"],
        accepted_moves=state["accepted_moves"],
        accepted_uphill=state["accepted_uphill"],
        self_proposals=state["self_proposals"],
        convergence_history=state["history"],
    )
