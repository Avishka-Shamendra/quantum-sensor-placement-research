"""Normalize budgets by the joint perfect-discrimination ILP lower bound."""

import csv
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def joint_sensor_lower_bound(path):
    """Equation (19): min sum n_m, sum_m n_m |r_ijm| >= pi for all pairs.

    Necessary, not sufficient, for joint perfect discrimination. It is not a
    state-family-specific zero-error threshold. r already includes phase scale.
    """
    from .input_data import load_field_input

    fields = load_field_input(path)  # Validate completeness and phase consistency.
    K, M = fields.shape
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    with Path(path).open() as stream:
        gaps = {
            (int(r["i"]), int(r["j"]), int(r["m"])): float(r["r_ijm"])
            for r in csv.DictReader(stream)
        }
    matrix = np.array([[abs(gaps[i, j, m]) / np.pi for m in range(M)] for i, j in pairs])
    if np.any(np.max(matrix, axis=1) == 0):
        raise ValueError("No finite joint lower bound: a pair has identical phases everywhere")
    for presolve, rescale in ((True, False), (False, False), (True, True), (False, True)):
        scale = matrix.max(axis=1) if rescale else np.ones(len(matrix))
        result = milp(
            c=np.ones(M),
            integrality=np.ones(M),
            bounds=Bounds(0, np.inf),
            constraints=LinearConstraint(matrix / scale[:, None], 1 / scale, np.inf),
            options={"mip_rel_gap": 0.0, "presolve": presolve},
        )
        if not result.success or result.status != 0 or result.x is None:
            continue
        n = np.rint(result.x)
        total = int(n.sum())
        valid = (
            np.all(n >= 0)
            and np.max(np.abs(n - result.x)) <= 1e-7
            and np.min(matrix @ n) >= 1 - 1e-7
            and abs(result.fun - total) <= 1e-6
            and abs(result.mip_dual_bound - total) <= 1e-6
            and result.mip_gap <= 1e-9
            and total >= 1
        )
        if valid:
            return total
    raise RuntimeError(
        "Joint lower-bound optimality/feasibility checks failed with and without presolve and row scaling"
    )
