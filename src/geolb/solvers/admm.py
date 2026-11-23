"""OSQP-style proximal ADMM for min c'x, l <= [A_eq; A_ub; I] x <= u.

This module implements the iteration directly using NumPy/SciPy. No optimization
solver is called. See https://osqp.org/docs/solver/index.html and Stellato et al.
(2020), https://doi.org/10.1007/s12532-020-00179-2.

Options (all available as solve keyword arguments):
    rho=0.1, rho_adapt=True: initial penalty and residual balancing switch.
    sigma=1e-6: proximal regularization; it does not change the LP objective.
    alpha=1.6: over-relaxation, strictly between 0 and 2.
    scaling=True, scaling_iter=10: Ruiz infinity-norm equilibration and cost scaling.
    every=50: record and check the shared, original-unit KKT metrics.
    rho_interval=250, rho_tolerance=5.0, rho_min=1e-6, rho_max=1e6:
        deterministic adaptation interval, change threshold and penalty limits.
    linear_system='schur': exact Schur elimination of the quasi-definite KKT
        system, or 'kkt' for the full augmented system. Both cache sparse LU
        factors, rebuilding only when rho changes. The Schur system has only
        m_eq + m_ub rows because variable bounds and the primal diagonal are
        eliminated analytically; it is not an iterative inner solve.

Unscaled multipliers w use c + A.T w = 0. Returned y_eq/y_ub = -w follow the
project's HiGHS convention. Stopping always uses Recorder/converged, including
the duality gap; OSQP's two-residual stopping rule is not substituted.
Infeasibility certificates and active-set polishing are not implemented.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from geolb.metrics import Recorder, converged
from geolb.problem import LPData, Result


def _norm_inf(v: np.ndarray) -> float:
    return float(np.max(np.abs(v), initial=0.0))


def _scaled_data(lp: LPData, scaling: bool, steps: int):
    """x_original = D x_scaled; A_scaled = E A_original D, q = gamma D c."""
    A = sp.vstack([lp.A_eq, lp.A_ub, sp.eye(lp.n)], format="csr")
    lower = np.concatenate([lp.b_eq, np.full(lp.m_ub, -np.inf), lp.lb])
    upper = np.concatenate([lp.b_eq, lp.b_ub, lp.ub])
    D, E = np.ones(lp.n), np.ones(A.shape[0])
    if scaling:
        for _ in range(steps):
            col = np.asarray(abs(A).max(axis=0).toarray()).ravel()
            row = np.asarray(abs(A).max(axis=1).toarray()).ravel()
            d = 1.0 / np.sqrt(np.clip(col, 1e-4, 1e4))
            e = 1.0 / np.sqrt(np.clip(row, 1e-4, 1e4))
            A = (sp.diags(e) @ A @ sp.diags(d)).tocsr()
            D *= d
            E *= e
        lower, upper = E * lower, E * upper
    q = D * lp.c
    gamma = 1.0 / max(_norm_inf(q), 1e-12) if scaling else 1.0
    return A, lower, upper, gamma * q, D, E, gamma


def _factor(A: sp.csr_matrix, n: int, m: int, rho: float, sigma: float, method: str):
    """Return a cached KKT solve (x_tilde, A x_tilde) for a given penalty."""
    if method == "kkt":
        K = sp.bmat([[sigma * sp.eye(n), A.T],
                     [A, -sp.eye(A.shape[0]) / rho]], format="csc")
        lu = splu(K)

        def step(rx, rz):
            sol = lu.solve(np.concatenate([rx, rz]))
            xt = sol[:n]
            return xt, rz + sol[n:] / rho

        return step, K.shape[0], lu.L.nnz + lu.U.nnz

    # Bound rows are diagonal after equilibration, so eliminate them and x.
    C = A[:m].tocsr()
    CT = C.T.tocsr()
    bound_diag = A[m:].diagonal()
    Hinv = 1.0 / (sigma + rho * bound_diag**2)
    CH = C.multiply(Hinv).tocsr()
    S = (CH @ C.T + sp.eye(m) / rho).tocsc()
    # S is symmetric positive definite. Symmetric minimum-degree ordering
    # avoids the large fill produced by general column ordering on these LPs.
    lu = splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0) if m else None

    def step(rx, rz):
        h = rx + rho * bound_diag * rz[m:]
        nu = lu.solve(CH @ h - rz[:m]) if m else np.empty(0)
        xt = Hinv * (h - CT @ nu)
        return xt, np.concatenate([C @ xt, bound_diag * xt])

    return step, m, lu.L.nnz + lu.U.nnz if m else 0


def solve(lp: LPData, tol: float = 1e-6, max_iter: int = 10**6, time_limit: float = 600.0,
          *, rho: float = 0.1, rho_adapt: bool = True, sigma: float = 1e-6,
          alpha: float = 1.6, scaling: bool = True, scaling_iter: int = 10,
          every: int = 50, rho_interval: int = 250, rho_tolerance: float = 5.0,
          rho_min: float = 1e-6, rho_max: float = 1e6,
          linear_system: str = "schur", **opts) -> Result:
    if opts:
        raise TypeError(f"Unknown ADMM options: {', '.join(sorted(opts))}")
    values = (tol, time_limit, rho, sigma, alpha, rho_tolerance, rho_min, rho_max)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("ADMM tolerances and parameters must be finite")
    if tol <= 0 or time_limit < 0 or not 0 < alpha < 2 or sigma <= 0:
        raise ValueError("Require tol > 0, time_limit >= 0, sigma > 0, 0 < alpha < 2")
    if not 0 < rho_min <= rho <= rho_max or rho_tolerance <= 1:
        raise ValueError("Require 0 < rho_min <= rho <= rho_max and rho_tolerance > 1")
    if any(not isinstance(v, (int, np.integer)) for v in
           (max_iter, every, rho_interval, scaling_iter)):
        raise ValueError("Iteration counts and intervals must be integers")
    if max_iter < 0 or every < 1 or rho_interval < 1 or scaling_iter < 0:
        raise ValueError("Invalid iteration count or recording/adaptation interval")
    if linear_system not in ("schur", "kkt"):
        raise ValueError("linear_system must be 'schur' or 'kkt'")

    # Include scaling/factorization in solver time; wall deadline includes metrics.
    start = time.perf_counter()
    rec = Recorder(lp)
    n, m = lp.n, lp.m_eq + lp.m_ub
    x_out, y_eq, y_ub = np.zeros(n), np.zeros(lp.m_eq), np.zeros(lp.m_ub)
    k, status = 0, "max_iter"
    extra = {"factorizations": 0, "rho_updates": 0, "rho_initial": rho,
             "rho_final": rho, "rho_history": [], "linear_system": linear_system,
             "scaling": scaling, "alpha": alpha, "setup_time_s": 0.0}

    def result():
        if not rec.history["iter"] or rec.history["iter"][-1] != k:
            rec(k, x_out, y_eq, y_ub)
        extra["wall_time_s"] = time.perf_counter() - start
        extra["rho_final"] = rho
        return Result(x=x_out, y_eq=y_eq, y_ub=y_ub, obj=float(lp.c @ x_out),
                      status=status, iters=k, time=rec.elapsed(), history=rec.history, extra=extra)

    initial = rec(0, x_out, y_eq, y_ub)
    if converged(initial, tol):
        status = "optimal"
        return result()
    if time_limit == 0:
        status = "time_limit"
        return result()
    if max_iter == 0:
        return result()
    A, lower, upper, q, D, E, gamma = _scaled_data(lp, scaling, scaling_iter)
    AT = A.T.tocsr()
    x = np.zeros(n)
    z = np.clip(A @ x, lower, upper)
    w = np.zeros(A.shape[0])  # unscaled ADMM multiplier, unchanged when rho changes
    try:
        step, dim, factor_nnz = _factor(A, n, m, rho, sigma, linear_system)
    except RuntimeError as exc:
        status = "error"
        extra["error"] = str(exc)
        return result()
    extra.update(factorizations=1, system_dimension=dim, factor_nnz=factor_nnz,
                 setup_time_s=time.perf_counter() - start)
    extra["rho_history"].append({"iter": 0, "rho": rho})
    for k in range(1, max_iter + 1):
        if time.perf_counter() - start >= time_limit:
            k -= 1
            status = "time_limit"
            break
        xt, Axt = step(sigma * x - q, z - w / rho)
        x = alpha * xt + (1.0 - alpha) * x
        relaxed = alpha * Axt + (1.0 - alpha) * z
        z = np.clip(relaxed + w / rho, lower, upper)
        w += rho * (relaxed - z)
        if k % every == 0 or k == max_iter:
            x_out = D * x
            y = -E[:m] * w[:m] / gamma
            y_eq, y_ub = y[:lp.m_eq], y[lp.m_eq:]
            metrics = rec(k, x_out, y_eq, y_ub)
            if not all(np.isfinite(metrics[key]) for key in ("primal_res", "dual_res", "gap")):
                status = "error"
                break
            if converged(metrics, tol):
                status = "optimal"
                break
        if rho_adapt and k % rho_interval == 0 and k < max_iter:
            Ax, ATw = A @ x, AT @ w
            rp = _norm_inf(Ax - z) / max(_norm_inf(Ax), _norm_inf(z), 1e-12)
            rd = _norm_inf(q + ATw) / max(_norm_inf(q), _norm_inf(ATw), 1e-12)
            candidate = float(np.clip(rho * np.sqrt(max(rp, 1e-16) / max(rd, 1e-16)),
                                      rho_min, rho_max))
            if candidate > rho * rho_tolerance or candidate < rho / rho_tolerance:
                if time.perf_counter() - start >= time_limit:
                    status = "time_limit"
                    break
                rho = candidate
                try:
                    step, _, factor_nnz = _factor(A, n, m, rho, sigma, linear_system)
                except RuntimeError as exc:
                    status = "error"
                    extra["error"] = str(exc)
                    break
                extra["factorizations"] += 1
                extra["rho_updates"] += 1
                extra["factor_nnz"] = factor_nnz
                extra["rho_history"].append({"iter": k, "rho": rho})

    x_out = D * x
    y = -E[:m] * w[:m] / gamma
    y_eq, y_ub = y[:lp.m_eq], y[lp.m_eq:]
    return result()
