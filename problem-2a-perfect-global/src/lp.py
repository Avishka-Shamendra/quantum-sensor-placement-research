"""Integer bounds and reflection-reduced common-input LPs."""

from itertools import combinations
from math import ceil, cos, pi, prod
from random import Random
from time import perf_counter

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp


def bounds(r, k, tolerance):
    start = perf_counter()
    a = abs(r)
    if np.any(a.max(axis=1) == 0):
        raise ValueError("Indistinguishable pair at all sites")
    for presolve in (True, False):
        fit = milp(
            np.ones(r.shape[1]),
            integrality=1,
            constraints=LinearConstraint(a, pi, np.inf),
            options=dict(mip_rel_gap=0.0, presolve=presolve),
        )
        if fit.success:
            lower = np.rint(fit.x).astype(int)
            if (
                np.all(lower >= 0)
                and np.min(a @ lower) >= pi - tolerance
                and abs(fit.mip_dual_bound - lower.sum()) <= tolerance
            ):
                break
    else:
        raise RuntimeError("Unresolved integer lower bound")

    upper = np.zeros_like(lower)
    groups = []
    overlap = np.ones(len(r), complex)
    for pair, row in zip(combinations(range(k), 2), a):
        m = int(row.argmax())
        gap = row[m]
        t = ceil(pi / gap)
        upper[m] += t
        u, v = min(0.0, cos(t * gap / 2)), cos(gap / 2) if t % 2 else 1.0
        alpha = v / (v - u) if u < 0 else 1.0
        w, p = split(np.array([[0], [t // 2]]), np.array([alpha, 1 - alpha]), np.array([t]))
        overlap *= np.exp(-1j * (r[:, [m]] @ w.T)) @ p
        groups.append(
            dict(pair=list(pair), site=m, sensors=t, sectors=w[:, 0].tolist(), weights=p.tolist())
        )
    residual = float(max(abs(overlap)))
    if residual > tolerance:
        raise RuntimeError("Product input failed verification")
    return dict(
        lower=lower.tolist(),
        upper=upper.tolist(),
        L=int(lower.sum()),
        U=int(upper.sum()),
        product_input=dict(groups=groups, residual=residual),
        bound_seconds=perf_counter() - start,
    )


def split(reps, q, n):
    center = (2 * reps == n).all(axis=1)
    w = np.vstack((reps, n - reps[~center]))
    p = np.r_[np.where(center, q, q / 2), q[~center] / 2]
    keep = p > 0
    if (
        np.any(w < 0)
        or np.any(w > n)
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid sector distribution")
    return w[keep], p[keep]


def representatives(n, count, limit, seed):
    # Lexicographic reflection reverses the mixed-radix index.
    if limit is None or count <= limit:
        indices = np.arange(count)
    else:
        rng = Random(f"{seed}:{n.tolist()}")
        corners = [0]
        for size in n.tolist():
            corners = [i * (size + 1) + j for i in corners for j in sorted({0, size})]
        corners = [i for i in corners if i < count]
        chosen = set(rng.sample(corners, min(len(corners), limit // 2)))
        while len(chosen) < limit:
            chosen.add(rng.randrange(count))
        indices = np.array(sorted(chosen))
    return np.column_stack(np.unravel_index(indices, tuple(n + 1)))


def evaluate(
    r, allocation, ranking, *, tolerance, solver_tol, attempts, full_limit, sample_size, seed
):
    n = np.array(allocation, dtype=int)
    count = (prod((n + 1).tolist()) + 1) // 2
    restricted = full_limit is not None and count > full_limit
    record = dict(
        allocation=n.tolist(),
        classes=count,
        full=not restricted,
        used=0,
        status="unresolved",
        score=None,
        solves=[],
    )
    if restricted and not sample_size:
        return dict(record, reason="class limit")
    reps = representatives(n, count, sample_size if restricted else None, seed)
    size = len(reps)
    record.update(used=size, full=size == count)
    matrix = np.cos(r @ (n / 2 - reps).T)
    if ranking:
        inequalities = np.column_stack((np.vstack((matrix, -matrix)), -np.ones(2 * len(r))))
        model = dict(
            c=np.r_[np.zeros(size), 1.0],
            A_ub=inequalities,
            b_ub=np.zeros(2 * len(r)),
            A_eq=np.ones((1, size + 1)),
            b_eq=[1.0],
        )
        model["A_eq"][0, -1] = 0
    else:
        model = dict(
            c=np.zeros(size),
            A_eq=np.vstack((np.ones(size), matrix)),
            b_eq=np.r_[1.0, np.zeros(len(r))],
        )

    for attempt in range(attempts):
        eps = max(1e-10, solver_tol / 10**attempt)
        start = perf_counter()
        options = dict(
            primal_feasibility_tolerance=eps, dual_feasibility_tolerance=eps, presolve=attempt == 0
        )
        try:
            fit = linprog(
                **model, method="highs-ds" if attempt == 0 else "highs-ipm", options=options
            )
        except (ValueError, RuntimeError) as exc:
            record["solves"].append(dict(error=str(exc), seconds=perf_counter() - start))
            continue
        record["solves"].append(
            dict(status=fit.status, seconds=perf_counter() - start, tolerance=eps)
        )
        if not ranking and fit.status == 2:
            if record["full"]:
                return dict(record, status="infeasible")
            continue
        if not fit.success or not np.isfinite(fit.x).all():
            continue
        q = fit.x[:size]
        if min(q) < -tolerance or abs(q.sum() - 1) > tolerance:
            continue
        q = np.maximum(q, 0)
        q /= q.sum()
        score = float(max(abs(matrix @ q)))
        record["score"] = score
        if ranking and abs(score - fit.fun) > tolerance:
            continue
        if score > tolerance:
            if ranking and record["full"]:
                dual = fit.ineqlin.marginals
                separator = dual[len(r) :] - dual[: len(r)]
                margin = float(min(separator @ matrix))
                if margin > tolerance and abs(margin - score) <= tolerance:
                    return dict(record, status="infeasible", margin=margin)
            continue
        support = q > 0
        w, p = split(reps[support], q[support], n)
        residual = float(max(abs(np.exp(-1j * (r @ w.T)) @ p)))
        if residual <= tolerance and abs(p.sum() - 1) <= tolerance:
            state = dict(
                representatives=reps[support].tolist(),
                class_weights=q[support].tolist(),
                sectors=w.tolist(),
                weights=p.tolist(),
                residual=residual,
            )
            return dict(record, status="feasible", state=state)
    return record
