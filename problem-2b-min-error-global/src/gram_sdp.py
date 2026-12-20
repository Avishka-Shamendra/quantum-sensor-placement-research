"""Joint probability/measurement optimization using K by K Gram-space matrices."""

import warnings
import cvxpy as cp
import numpy as np
from .sdp import hermitian, psd_residual

FORMULATION = "gram_k_v1"


class SDPEvaluationError(RuntimeError):
    def __init__(self, failures):
        self.solver_calls = len(failures)
        super().__init__(f"SDP failed after {self.solver_calls} attempts: " + " | ".join(failures))


def recover_gram_povm(phi, matrices, rcond):
    """Pseudoinverse recovery on the output span, with numerical PSD whitening."""
    u, singular, vh = np.linalg.svd(phi, full_matrices=False)
    keep = singular > rcond * singular[0]
    u, singular, vh = u[:, keep], singular[keep], vh[keep]
    recovered = []
    for matrix in matrices:
        reduced = hermitian((vh @ matrix @ vh.conj().T) / singular[:, None] / singular[None, :])
        values, vectors = np.linalg.eigh(reduced)
        recovered.append((vectors * np.maximum(values, 0)) @ vectors.conj().T)
    values, vectors = np.linalg.eigh(hermitian(sum(recovered)))
    if values.min() <= 0:
        raise RuntimeError("Singular recovered POVM on the output span")
    whitening = (vectors / np.sqrt(values)) @ vectors.conj().T
    complement = hermitian(np.eye(phi.shape[0]) - u @ u.conj().T) / len(matrices)
    povm = [hermitian(u @ whitening @ e @ whitening @ u.conj().T + complement) for e in recovered]
    return povm, int(keep.sum())


def solve_gram_phases(
    lam,
    *,
    solver="SCS",
    eps=1e-4,
    tolerance=1e-3,
    gap_tolerance=1e-2,
    max_iters=5_000,
    attempts=3,
    retry_eps_factor=10.0,
    retry_iters_factor=2.0,
    support_cutoff_factor=0.01,
    verbose=False,
    warm_start=True,
    pinv_rcond=1e-10,
):
    lam = np.asarray(lam, dtype=complex)
    if (
        lam.ndim != 2
        or min(lam.shape) < 1
        or not np.isfinite(lam).all()
        or not np.allclose(np.abs(lam), 1.0, atol=eps, rtol=0)
    ):
        raise ValueError("Expected a finite K by d matrix of unit phases")
    if not 0 < eps < tolerance < 1 or type(max_iters) is not int or max_iters < 1:
        raise ValueError("Require 0 < eps < tolerance < 1 and positive integer max_iters")
    if not 0 < gap_tolerance < 1:
        raise ValueError("Require 0 < gap_tolerance < 1")
    if (
        type(attempts) is not int
        or attempts < 1
        or not np.isfinite(retry_eps_factor)
        or retry_eps_factor <= 1
        or not np.isfinite(retry_iters_factor)
        or retry_iters_factor < 1
        or not 0 <= support_cutoff_factor <= 1
        or not 0 < pinv_rcond < 1
    ):
        raise ValueError("Invalid retry or recovery settings")
    if solver not in ("SCS", "CLARABEL", "CVXOPT") or solver not in cp.installed_solvers():
        raise ValueError(f"SDP solver {solver!r} is unavailable")
    k, d = lam.shape
    atoms = [np.outer(v.conj(), v) for v in lam.T]
    p = cp.Variable(d, nonneg=True)
    y = [cp.Variable((k, k), hermitian=True) for _ in range(k)]
    gram = cp.reshape(
        np.column_stack([atom.ravel(order="F") for atom in atoms]) @ p, (k, k), order="F"
    )
    equality = sum(y) == gram
    basis, singular, _ = np.linalg.svd(lam.conj(), full_matrices=True)
    phase_rank = int(np.sum(singular > np.finfo(float).eps * max(k, d) * singular[0]))
    span, kernel = basis[:, :phase_rank], basis[:, phase_rank:]
    constraints = [matrix >> 0 for matrix in y] + [equality, cp.sum(p) == 1]
    if phase_rank < k:
        constraints += [matrix @ kernel == 0 for matrix in y]
    problem = cp.Problem(cp.Maximize(sum(cp.real(y[i][i, i]) for i in range(k)) / k), constraints)
    objectives = [np.diag(np.eye(k)[i]) / k for i in range(k)]

    def attempt(accuracy, iterations, warm):
        options = dict(solver=solver, verbose=verbose, warm_start=warm)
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
        matrices = [hermitian(matrix.value) for matrix in y]
        dual = hermitian(equality.dual_value)
        if not all(np.isfinite(a).all() for a in [weights, dual, *matrices]):
            raise RuntimeError("Nonfinite SDP solution")
        raw_gram = (lam.conj() * weights) @ lam.T
        residual = max(
            abs(weights.sum() - 1),
            max(0.0, -weights.min()),
            np.linalg.norm(sum(matrices) - raw_gram, 2),
            max(psd_residual(a) for a in matrices),
        )
        dual_residual = max(
            psd_residual(span.conj().T @ (dual - objective) @ span) for objective in objectives
        )
        # Shift the dual to feasibility; every Gram atom has trace K.
        upper = min(
            1.0, max(float(np.trace(dual @ atom).real) for atom in atoms) + k * dual_residual
        )
        weights = np.where(weights > accuracy * support_cutoff_factor, weights, 0.0)
        if weights.sum() <= 0:
            raise RuntimeError("Empty probability support")
        weights /= weights.sum()
        phi = np.sqrt(weights)[:, None] * lam.T
        povm, rank = recover_gram_povm(phi, matrices, pinv_rcond)
        if not all(np.isfinite(e).all() for e in povm):
            raise RuntimeError("Nonfinite recovered POVM")
        success = float(
            np.mean([np.vdot(phi[:, i], e @ phi[:, i]).real for i, e in enumerate(povm)])
        )
        completeness = np.linalg.eigvalsh(hermitian(sum(povm) - np.eye(d)))
        eigenvalues = [np.linalg.eigvalsh(e) for e in povm]
        if not all(np.isfinite(values).all() for values in [completeness, *eigenvalues]):
            raise RuntimeError("Nonfinite recovered POVM feasibility diagnostic")
        povm_residual = max(
            float(np.max(np.abs(completeness))),
            max(max(0.0, -float(values.min())) for values in eigenvalues),
        )
        recovered_matrices = [hermitian(phi.conj().T @ e @ phi) for e in povm]
        recovery_residual = max(
            np.linalg.norm(recovered - matrix, 2)
            for recovered, matrix in zip(recovered_matrices, matrices)
        )
        gap = upper - success
        diagnostics = dict(
            primal_residual=residual,
            dual_residual=dual_residual,
            povm_residual=povm_residual,
            recovery_residual=recovery_residual,
            optimality_gap=gap,
            success=success,
            upper=upper,
        )
        nonfinite = [name for name, value in diagnostics.items() if not np.isfinite(value)]
        if nonfinite:
            raise RuntimeError("Nonfinite SDP diagnostics: " + ", ".join(nonfinite))
        if (
            max(residual, povm_residual) > tolerance
            or not -gap_tolerance <= gap <= gap_tolerance
            or not 1 / k - tolerance <= success <= 1 + tolerance
        ):
            raise RuntimeError(
                f"SDP validation failed: residual={residual:.3g}, recovery={recovery_residual:.3g}, gap={gap:.3g}"
            )
        return dict(
            minimum_error=float(np.clip(1 - success, 0, 1 - 1 / k)),
            error_lower_bound=max(0.0, 1 - upper),
            p=weights,
            povm=povm,
            gram_matrices=recovered_matrices,
            gram_matrix=hermitian(phi.conj().T @ phi),
            formulation=FORMULATION,
            sdp_matrix_dimension=k,
            sector_dimension=d,
            output_rank=rank,
            sdp_status=problem.status,
            solver=solver,
            primal_residual=float(residual),
            dual_residual=float(dual_residual),
            povm_residual=float(povm_residual),
            recovery_residual=float(recovery_residual),
            optimality_gap=max(0.0, gap),
        )

    failures = []
    for index in range(attempts):
        accuracy = eps / retry_eps_factor**index
        try:
            result = attempt(
                accuracy, int(max_iters * retry_iters_factor**index), warm_start and index > 0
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
    raise SDPEvaluationError(failures)
