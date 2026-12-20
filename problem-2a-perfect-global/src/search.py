"""Allocation searches with a common LP decision rule."""

from fractions import Fraction
from math import comb
from time import perf_counter

import numpy as np


def allocations(total, m):
    if m == 1:
        yield [total]
    else:
        for first in range(total + 1):
            for tail in allocations(total - first, m - 1):
                yield [first, *tail]


def webster(lower, upper, cap):
    additions = [max(0, b - a) for a, b in zip(lower, upper)]
    used = [0] * len(lower)
    path = [lower]
    steps = min(sum(additions), cap - sum(lower))
    for _ in range(steps):
        m = max(
            (i for i, d in enumerate(additions) if used[i] < d),
            key=lambda i: Fraction(additions[i], 2 * used[i] + 1),
        )
        used[m] += 1
        n = path[-1].copy()
        n[m] += 1
        path.append(n)
    return path, steps == sum(additions)


def search(method, r, bounds, cap, test, tolerance):
    lower, upper = bounds["lower"], bounds["upper"]
    L, U = bounds["L"], bounds["U"]
    limit = cap if cap is not None else float("inf")
    best = None
    unresolved = False
    filtered = 0

    def finish(reason, complete=True):
        solution = best
        if solution is None and U <= limit:
            solution = dict(allocation=upper, state=bounds["product_input"])
        n = sum(solution["allocation"]) if solution else None
        optimal = n == L or (method == "exhaustive" and complete and n is not None)
        return dict(
            N=n,
            solution=solution,
            complete=complete,
            numerical_optimum=optimal,
            termination=reason,
            filtered=filtered,
            evidence="verified product"
            if solution and "groups" in solution["state"]
            else "numerical"
            if solution
            else "none",
        )

    if limit < L:
        return finish("cap below lower bound")
    if L == U:
        return finish("equal bounds")

    if method == "exhaustive":
        gaps = abs(r)
        last_update = perf_counter()
        for total in range(L, min(U, limit + 1)):
            count = comb(total + len(lower) - 1, len(lower) - 1)
            for i, n in enumerate(allocations(total, len(lower)), 1):
                if perf_counter() - last_update >= 10:
                    print(f"  N={total} | allocation {i:,}/{count:,}", flush=True)
                    last_update = perf_counter()
                if min(gaps @ n) < np.pi - tolerance:
                    filtered += 1
                    continue
                candidate = test(n)
                if candidate["status"] == "feasible":
                    best = candidate
                    return finish("feasible allocation", not unresolved)
                unresolved |= candidate["status"] == "unresolved"
        return finish("upper bound" if U <= limit else "cap exhausted", not unresolved)

    initial = test(lower)
    if initial["status"] == "feasible":
        best = initial
        return finish("lower bound attained")
    if initial["status"] == "unresolved":
        return finish("unresolved lower allocation", False)

    if method == "greedy":
        current = lower
        while sum(current) + 1 < U and sum(current) < limit:
            candidates = []
            for m in range(len(current)):
                n = current.copy()
                n[m] += 1
                candidate = test(n)
                if candidate["status"] == "feasible":
                    best = candidate
                    return finish("feasible addition", not unresolved)
                if candidate["status"] == "unresolved":
                    unresolved = True
                else:
                    candidates.append(candidate)
            if not candidates:
                return finish("unresolved additions", False)
            current = min(candidates, key=lambda c: c["score"])["allocation"]
        return finish("upper bound" if U <= limit else "cap reached", U <= limit and not unresolved)

    path, endpoint_known = webster(lower, upper, limit)
    left, right = 0, len(path) - 1
    if not endpoint_known:
        endpoint = test(path[right]) if right else initial
        if endpoint["status"] != "feasible":
            return finish(
                "capped endpoint " + endpoint["status"],
                U <= limit and endpoint["status"] == "infeasible",
            )
        if sum(path[right]) < U:
            best = endpoint
    while right - left > 1:
        middle = (left + right) // 2
        candidate = test(path[middle])
        if candidate["status"] == "unresolved":
            return finish("unresolved midpoint", False)
        if candidate["status"] == "feasible":
            right = middle
            if sum(path[right]) < U:
                best = candidate
        else:
            left = middle
    return finish("path threshold" if best else "upper bound")
