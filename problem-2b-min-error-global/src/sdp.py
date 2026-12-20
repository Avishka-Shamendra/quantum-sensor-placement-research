"""Exact joint input-state and POVM SDP in the local Dicke-sector basis."""

from itertools import product
import warnings
import cvxpy as cp
import numpy as np


def hermitian(a):
    return (a + a.conj().T) / 2


def psd_residual(a):
    return max(0.0, -float(np.linalg.eigvalsh(hermitian(a)).min()))


def sector_eigenvalues(fields, allocation, c=1.0):
    fields = np.asarray(fields, dtype=float)
    n = np.asarray(allocation)
    if (
        fields.ndim != 2
        or min(fields.shape) < 1
        or not np.isfinite(fields).all()
        or n.shape != (fields.shape[1],)
        or not np.issubdtype(n.dtype, np.integer)
        or np.any(n < 0)
        or not np.isfinite(c)
        or c <= 0
    ):
        raise ValueError("Expected finite K by M fields and M nonnegative integer counts")
    w = np.array(list(product(*(range(int(count) + 1) for count in n))))
    return w, np.exp(-0.5j * c * (fields @ (n - 2 * w).T))


def recover_povm(p, matrices):
    """Support pseudoinverse, with PSD projection and whitening for roundoff."""
    support = p > 0
    inverse = np.zeros_like(p)
    inverse[support] = 1 / np.sqrt(p[support])
    complement = np.diag((~support).astype(float)) / len(matrices)
    povm = []
    for x in matrices:
        values, vectors = np.linalg.eigh(hermitian(x))
        positive = (vectors * np.maximum(values, 0)) @ vectors.conj().T
        povm.append(inverse[:, None] * positive * inverse[None, :] + complement)
    values, vectors = np.linalg.eigh(hermitian(sum(povm)))
    if values.min() <= 0:
        raise RuntimeError("Singular measurement on the retained support")
    whitening = (vectors / np.sqrt(values)) @ vectors.conj().T
    return [hermitian(whitening @ e @ whitening) for e in povm]


def solve_allocation(
    fields,
    allocation,
    *,
    c=1.0,
    solver="SCS",
    eps=1e-7,
    tolerance=1e-5,
    max_iters=100_000,
    **settings,
):
    """Return the optimized sector state, POVM, error and dual certificate."""
    w, lam = sector_eigenvalues(fields, allocation, c)
    result = solve_phases(
        lam, solver=solver, eps=eps, tolerance=tolerance, max_iters=max_iters, **settings
    )
    return dict(result, sectors=w)


def solve_phases(
    lam,
    *,
    solver="SCS",
    eps=1e-7,
    tolerance=1e-5,
    max_iters=100_000,
    attempts=3,
    retry_eps_factor=10.0,
    retry_iters_factor=2.0,
    support_cutoff_factor=0.01,
    verbose=False,
    warm_start=True,
):
    """Joint state/measurement SDP for a fixed finite set of unit phases."""
    lam = np.asarray(lam, dtype=complex)
    if (
        lam.ndim != 2
        or min(lam.shape) < 1
        or not np.isfinite(lam).all()
        or not np.allclose(np.abs(lam), 1.0, atol=eps, rtol=0)
    ):
        raise ValueError("Expected a finite K by d matrix of unit phases")
    if (
        type(attempts) is not int
        or attempts < 1
        or retry_eps_factor <= 1
        or retry_iters_factor < 1
        or not 0 <= support_cutoff_factor <= 1
    ):
        raise ValueError("Invalid retry or support settings")
    if not 0 < eps < tolerance < 1 or max_iters < 1:
        raise ValueError("Require 0 < eps < tolerance < 1 and positive max_iters")
    if solver not in ("SCS", "CLARABEL", "CVXOPT") or solver not in cp.installed_solvers():
        raise ValueError(f"SDP solver {solver!r} is unavailable")
    k, d = lam.shape
    rho = [np.outer(v, v.conj()) / k for v in lam]
    p = cp.Variable(d, nonneg=True)
    x = [cp.Variable((d, d), hermitian=True) for _ in range(k)]
    equality = sum(x) == cp.diag(p)
    problem = cp.Problem(
        cp.Maximize(sum(cp.real(cp.trace(a @ b)) for a, b in zip(rho, x))),
        [b >> 0 for b in x] + [equality, cp.sum(p) == 1],
    )

    def attempt(accuracy, iterations, warm_start):
        options = dict(solver=solver, verbose=verbose, warm_start=warm_start)
        if solver == "SCS":
            options.update(eps=accuracy, max_iters=iterations)
        elif solver == "CLARABEL":
            options.update(
                tol_gap_abs=accuracy, tol_gap_rel=accuracy, tol_feas=accuracy, max_iter=iterations
            )
        else:
            options.update(abstol=accuracy, reltol=accuracy, feastol=accuracy, max_iters=iterations)
        problem.solve(**options)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"SDP failed: {problem.status}")
        weights = np.asarray(p.value)
        matrices = [hermitian(b.value) for b in x]
        y = hermitian(equality.dual_value)
        if not all(np.isfinite(a).all() for a in [weights, y, *matrices]):
            raise RuntimeError("Nonfinite SDP solution")
        residual = max(
            abs(weights.sum() - 1),
            max(0.0, -weights.min()),
            np.linalg.norm(sum(matrices) - np.diag(weights), 2),
            max(psd_residual(b) for b in matrices),
        )
        # The dual minimizes max diag(Y), subject to Y >= lambda_k lambda_k^dagger / K.
        dual_residual = max(psd_residual(y - a) for a in rho)
        upper = min(1.0, float(np.diag(y).real.max()) + dual_residual)
        weights = np.where(weights > accuracy * support_cutoff_factor, weights, 0.0)
        weights /= weights.sum()
        povm = recover_povm(weights, matrices)
        states = lam * np.sqrt(weights)
        success = float(np.mean([np.vdot(v, e @ v).real for v, e in zip(states, povm)]))
        povm_residual = max(
            np.linalg.norm(sum(povm) - np.eye(d), 2), max(psd_residual(e) for e in povm)
        )
        gap = upper - success
        if (
            max(residual, povm_residual) > tolerance
            or not -tolerance <= gap <= tolerance
            or not 1 / k - tolerance <= success <= 1 + tolerance
        ):
            raise RuntimeError(f"SDP validation failed: residual={residual:.3g}, gap={gap:.3g}")
        return dict(
            minimum_error=float(np.clip(1 - success, 0, 1 - 1 / k)),
            error_lower_bound=max(0.0, 1 - upper),
            p=weights,
            povm=povm,
            sdp_status=problem.status,
            solver=solver,
            sector_dimension=d,
            primal_residual=float(residual),
            dual_residual=float(dual_residual),
            povm_residual=float(povm_residual),
            optimality_gap=max(0.0, gap),
        )

    failures = []
    for index in range(attempts):
        accuracy = eps / retry_eps_factor**index
        try:
            result = attempt(
                accuracy,
                int(max_iters * retry_iters_factor**index),
                warm_start=warm_start and index > 0,
            )
            result.update(solver_calls=index + 1, solver_eps=accuracy)
            return result
        except (RuntimeError, cp.error.SolverError, np.linalg.LinAlgError) as error:
            failures.append(f"eps={accuracy:g}: {error}")
            if index < attempts - 1:
                warnings.warn(
                    f"{solver} SDP: {error}; retrying at eps={accuracy / retry_eps_factor:g}",
                    RuntimeWarning,
                    stacklevel=2,
                )
    raise RuntimeError(f"SDP failed after {attempts} attempts: " + " | ".join(failures))
