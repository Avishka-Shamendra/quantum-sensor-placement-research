"""Full-sector Gram SDP with factored POVM recovery for extended Random-SDP only."""

import warnings
import numpy as np
import cvxpy as cp
from .sdp import hermitian, psd_residual, sector_eigenvalues
from .gram_sdp import FORMULATION, SDPEvaluationError


def recover_compact_povm(phi, matrices, rcond):
    """Pi_i = U E_i U† + (I - U U†)/K; all validation uses the small span."""
    u, singular, vh = np.linalg.svd(phi, full_matrices=False)
    keep = singular > rcond * singular[0]
    u, singular, vh = u[:, keep], singular[keep], vh[keep]
    reduced = []
    for matrix in matrices:
        e = hermitian((vh @ matrix @ vh.conj().T) / singular[:, None] / singular[None, :])
        values, vectors = np.linalg.eigh(e)
        reduced.append((vectors * np.maximum(values, 0)) @ vectors.conj().T)
    values, vectors = np.linalg.eigh(hermitian(sum(reduced)))
    if not np.isfinite(values).all() or values.min() <= 0:
        raise RuntimeError("Singular recovered POVM on the output span")
    whitening = (vectors / np.sqrt(values)) @ vectors.conj().T
    povm = [hermitian(whitening @ e @ whitening) for e in reduced]
    if not all(np.isfinite(e).all() for e in [u, *povm]):
        raise RuntimeError("Nonfinite recovered POVM")
    rank, k = u.shape[1], len(matrices)
    overlap = hermitian(u.conj().T @ u)
    orthogonality = np.linalg.norm(overlap - np.eye(rank), 2)
    norm_squared = float(np.linalg.eigvalsh(overlap).max())
    completeness = norm_squared * np.linalg.norm(sum(povm) - np.eye(rank), 2)
    positivity = max(norm_squared * psd_residual(e) + orthogonality / k for e in povm)
    residual = max(completeness, positivity, orthogonality)
    projected = u.conj().T @ phi
    complement = hermitian(phi.conj().T @ phi - projected.conj().T @ projected) / k
    recovered = [hermitian(projected.conj().T @ e @ projected + complement) for e in povm]
    return u, povm, recovered, residual


def solve_extended_gram_phases(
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
    coefficients = (lam.conj()[:, None, :] * lam[None, :, :]).reshape(k * k, d, order="F")
    # Explicit nonnegativity preserves raw solver values for feasibility validation.
    p = cp.Variable(d)
    y = [cp.Variable((k, k), hermitian=True) for _ in range(k)]
    gram = cp.reshape(coefficients @ p, (k, k), order="F")
    equality = sum(y) == gram
    basis, singular, _ = np.linalg.svd(lam.conj(), full_matrices=d < k)
    phase_rank = int(np.sum(singular > np.finfo(float).eps * max(k, d) * singular[0]))
    span, kernel = basis[:, :phase_rank], basis[:, phase_rank:]
    constraints = [p >= 0] + [matrix >> 0 for matrix in y] + [equality, cp.sum(p) == 1]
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
            1.0, float(np.max((dual.T.ravel(order="F") @ coefficients).real)) + k * dual_residual
        )
        weights = np.where(weights > accuracy * support_cutoff_factor, weights, 0.0)
        if weights.sum() <= 0:
            raise RuntimeError("Empty probability support")
        weights /= weights.sum()
        phi = np.sqrt(weights)[:, None] * lam.T
        basis, povm, recovered_matrices, povm_residual = recover_compact_povm(
            phi, matrices, pinv_rcond
        )
        rank = basis.shape[1]
        success = float(np.mean([matrix[i, i].real for i, matrix in enumerate(recovered_matrices)]))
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
            povm_basis=basis,
            povm=povm,
            povm_representation="orthonormal_span_v1",
            povm_complement_weight=1 / k,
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


def solve_extended_allocation(fields, allocation, *, c, **sdp):
    w, lam = sector_eigenvalues(fields, allocation, c)
    result = solve_extended_gram_phases(lam, **sdp)
    basis = result.pop("povm_basis")
    povm = np.asarray(result.pop("povm"))
    result["p"] = result["p"].tolist()
    result.update(
        allocation=list(allocation),
        minimum_allocation=list(allocation),
        unused_sensors=0,
        excitation_set=w.tolist(),
        povm_basis_real=basis.real.tolist(),
        povm_basis_imag=basis.imag.tolist(),
        povm_span_real=povm.real.tolist(),
        povm_span_imag=povm.imag.tolist(),
    )
    return result
