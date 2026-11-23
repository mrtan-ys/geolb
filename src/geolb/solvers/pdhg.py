"""Restarted primal-dual hybrid gradient (PDLP-style).

Owner: member C. Required:
  - Basic PDHG on the saddle point min_x max_y c'x - y'(Ax - b), tau*sigma*||A||^2 < 1
  - Diagonal preconditioning (Ruiz and/or Pock-Chambolle)
  - Adaptive restarts based on the normalized duality gap
  - Record kkt_metrics every k iterations
Optional:
  - Adaptive step size and primal weight
  - GPU version (PyTorch/CuPy)
  - float32 vs float64

Use geolb.metrics.Recorder for the history and geolb.metrics.converged for stopping, so all
solvers are measured the same way. See README.md for the shared solver interface.

Implemented options (keyword arguments, defaults in parentheses):
  precondition ("ruiz+pock")  "ruiz+pock" | "ruiz" | "pock" | "none"
  ruiz_iters (10)             Ruiz equilibration iterations before Pock-Chambolle scaling
  pock_alpha (1.0)            Pock-Chambolle exponent (1 gives 1/sqrt(degree) scaling)
  step_policy ("adaptive")    "adaptive" (PDLP rule) | "constant" (power-iteration step size)
  step_scale (0.99)           safety factor for the constant policy
  reduction_exponent (0.3)    adaptive step-size reduction exponent
  growth_exponent (0.6)       adaptive step-size growth exponent
  primal_weight (None)        initial primal weight; None uses ||c|| / ||b||
  adaptive_weight (True)      update the primal weight at restarts
  weight_smoothing (0.5)      exponential smoothing of log(primal weight)
  restart ("adaptive")        "adaptive" | "fixed" | "none"
  restart_every (64)          iterations between restart checks
  restart_sufficient (0.1)    sufficient-decay threshold relative to the epoch anchor
  restart_necessary (0.9)     necessary-decay threshold when progress has stalled
  restart_artificial (0.5)    force a restart when the epoch is this fraction of all iterations
  restart_max_epoch (5000)    force a restart after this many iterations (0 disables)
  restart_to_average (True)   choose the averaged iterate when it has the smaller gap
  every (50)                  iterations between convergence checks / history records
  device ("cpu")              "cpu" | "gpu" (CuPy; install with `uv sync --extra gpu`)
  dtype ("float64")           "float64" for 1e-6, "float32" for fast ~1e-4 runs on GPU
  verbose (False)             print restart / step-size information

Dual sign convention: y_ub <= 0, and c - A_eq' y_eq - A_ub' y_ub = z >= 0.
"""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

import numpy as np
import scipy.sparse as sp

from geolb.metrics import Recorder, converged
from geolb.problem import LPData, Result

Precondition: TypeAlias = Literal["ruiz+pock", "ruiz", "pock", "none"]
StepPolicy: TypeAlias = Literal["adaptive", "constant"]
RestartPolicy: TypeAlias = Literal["adaptive", "fixed", "none"]
Device: TypeAlias = Literal["cpu", "gpu"]
DType: TypeAlias = Literal["float64", "float32"]
SolveStatus: TypeAlias = Literal["optimal", "max_iter", "time_limit", "infeasible", "error"]


def _ruiz_scaling(A: sp.csr_matrix, iterations: int = 10,
                  eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Ruiz equilibration: rows/columns of diag(r) A diag(s) have max abs 1."""
    m, n = A.shape
    if m == 0 or n == 0:
        return np.ones(m), np.ones(n)
    M = A.copy()
    M.data = np.abs(M.data)
    M.sort_indices()
    r, s = np.ones(m), np.ones(n)
    for _ in range(iterations):
        row_max = np.asarray(M.multiply(s[None, :]).max(axis=1).todense()).ravel()
        r = 1.0 / np.sqrt(np.maximum(row_max, eps))
        col_max = np.asarray(M.multiply(r[:, None]).max(axis=0).todense()).ravel()
        s = 1.0 / np.sqrt(np.maximum(col_max, eps))
    return r, s


def _scaling(A: sp.csr_matrix, mode: Precondition, ruiz_iters: int,
             pock_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return positive diagonals r, s with A_s = diag(r) A diag(s)."""
    m, n = A.shape
    r, s = np.ones(m), np.ones(n)
    if mode in ("ruiz", "ruiz+pock") and ruiz_iters > 0:
        r_r, s_r = _ruiz_scaling(A, ruiz_iters)
        r, s = r * r_r, s * s_r
        A = (sp.diags(r_r) @ A @ sp.diags(s_r)).tocsr()
    if mode in ("pock", "ruiz+pock"):
        if not 0.0 <= pock_alpha <= 2.0:
            raise ValueError("pock_alpha must be in [0, 2]")
        absA = abs(A)
        if pock_alpha == 1.0:
            row_power = np.asarray(absA.sum(axis=1)).ravel()
            col_power = np.asarray(absA.sum(axis=0)).ravel()
        else:
            row_power = np.asarray(absA.power(pock_alpha).sum(axis=1)).ravel()
            col_power = np.asarray(absA.power(2.0 - pock_alpha).sum(axis=0)).ravel()
        # Pock-Chambolle: A <- diag(1/sqrt(row power)) A diag(1/sqrt(col power))
        r_p = 1.0 / np.sqrt(np.maximum(row_power, 1e-12))
        s_p = 1.0 / np.sqrt(np.maximum(col_power, 1e-12))
        r, s = r * r_p, s * s_p
    elif mode not in ("ruiz", "pock", "none", "ruiz+pock"):
        raise ValueError(f"unknown precondition: {mode!r}")
    return r, s


def _spectral_norm(A: sp.csr_matrix, At: sp.csr_matrix, iterations: int = 30,
                   seed: int = 0) -> float:
    """Power iteration estimate of ||A||_2."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(A.shape[1])
    v /= max(np.linalg.norm(v), 1e-300)
    sigma = 0.0
    for _ in range(iterations):
        u = A @ v
        sigma = float(np.linalg.norm(u))
        v = At @ u
        nv = np.linalg.norm(v)
        if nv <= 1e-300:
            break
        v /= nv
    return max(sigma, 1e-12)


def _normalized_gap(c: Any, b: Any, x: Any, y: Any) -> float:
    """Relative duality gap; accepts NumPy or CuPy arrays."""
    pobj = float(c @ x)
    dobj = float(b @ y)
    return abs(pobj - dobj) / (1.0 + abs(pobj) + abs(dobj))


def solve(lp: LPData, tol: float = 1e-6, max_iter: int = 10**6, time_limit: float = 600.0,
          precondition: Precondition = "ruiz+pock", ruiz_iters: int = 10,
          pock_alpha: float = 1.0, step_policy: StepPolicy = "adaptive",
          step_scale: float = 0.99, reduction_exponent: float = 0.3,
          growth_exponent: float = 0.6, primal_weight: float | None = None,
          adaptive_weight: bool = True, weight_smoothing: float = 0.5,
          restart: RestartPolicy = "adaptive", restart_every: int = 64,
          restart_sufficient: float = 0.1, restart_necessary: float = 0.9,
          restart_artificial: float = 0.5, restart_max_epoch: int = 5000,
          restart_to_average: bool = True, every: int = 50,
          device: Device = "cpu", dtype: DType = "float64",
          verbose: bool = False, **_unused: object) -> Result:
    """Restarted PDHG on the LP in ``lp`` (see the module docstring for options)."""
    if device not in ("cpu", "gpu"):
        raise ValueError(f"unknown device: {device!r}")
    if dtype not in ("float64", "float32"):
        raise ValueError(f"unknown dtype: {dtype!r}")
    if device == "gpu":
        import cupy as xp
        import cupyx.scipy.sparse as cpsp
    else:
        xp, cpsp = np, None
    real_dtype = np.float64 if dtype == "float64" else np.float32

    n, m_eq, m_ub = lp.n, lp.m_eq, lp.m_ub
    A = sp.vstack([lp.A_eq, lp.A_ub], format="csr")
    b = np.concatenate([lp.b_eq, lp.b_ub])
    m = A.shape[0]

    # ---- diagonal preconditioning: A_s = diag(r) A diag(s), x = s*x_hat, y = r*y_hat
    r, s = _scaling(A, precondition, ruiz_iters, pock_alpha)
    A_s = (sp.diags(r) @ A @ sp.diags(s)).tocsr()
    At_s = A_s.T.tocsr()
    c_s = lp.c * s
    b_s = b * r
    lb_s = lp.lb / s
    ub_s = lp.ub / s

    # ---- initial step size (PDLP initializes at 1 / ||A_s||_inf)
    if step_policy == "adaptive":
        row_abs_sum = np.asarray(abs(A_s).sum(axis=1)).ravel()
        eta = 1.0 / max(float(row_abs_sum.max(initial=0.0)), 1e-12)
    elif step_policy == "constant":
        eta = step_scale / _spectral_norm(A_s, At_s)
    else:
        raise ValueError(f"unknown step_policy: {step_policy!r}")

    if device == "gpu":
        A_s = cpsp.csr_matrix(A_s)
        At_s = A_s.T.tocsr()
        c_s = xp.asarray(c_s, dtype=real_dtype)
        b_s = xp.asarray(b_s, dtype=real_dtype)
        lb_s = xp.asarray(lb_s, dtype=real_dtype)
        ub_s = xp.asarray(ub_s, dtype=real_dtype)

    # ---- initial primal weight
    if primal_weight is None:
        cn, bn = float(xp.linalg.norm(c_s)), float(xp.linalg.norm(b_s))
        primal_weight = cn / bn if cn > 0.0 and bn > 0.0 else 1.0
    omega = float(np.clip(primal_weight, 1e-8, 1e8))

    x = xp.clip(xp.zeros(n, dtype=real_dtype), lb_s, ub_s)
    y = xp.zeros(m, dtype=real_dtype)
    dual_product = xp.zeros(n, dtype=real_dtype)

    # step-size-weighted running average, reset at every restart
    sum_x, sum_y, sum_weight = xp.zeros(n, dtype=real_dtype), xp.zeros(m, dtype=real_dtype), 0.0
    anchor_x, anchor_y = x.copy(), y.copy()
    anchor_gap = _normalized_gap(c_s, b_s, x, y)
    last_gap = anchor_gap
    epoch_attempts = total_attempts = n_restarts = 0

    rec = Recorder(lp)
    status: SolveStatus = "max_iter"
    k = 0
    while k < max_iter:
        # ---- one PDHG step, retried with a smaller eta if the local curvature demands it
        accepted_step = False
        for _ in range(60):
            total_attempts += 1
            epoch_attempts += 1
            tau, sigma = eta / omega, eta * omega
            x_new = xp.clip(x - tau * (c_s - dual_product), lb_s, ub_s)
            x_bar = 2.0 * x_new - x
            y_new = y + sigma * (b_s - A_s @ x_bar)
            y_new[m_eq:] = xp.minimum(y_new[m_eq:], 0.0)
            dual_product_new = At_s @ y_new

            dx, dy = x_new - x, y_new - y
            interaction = abs(float(dx @ (dual_product_new - dual_product)))
            movement = 0.5 * omega * float(dx @ dx) + 0.5 / omega * float(dy @ dy)
            step_limit = movement / interaction if interaction > 0.0 else np.inf

            # PDLP's adaptive rule: accept only if eta <= movement / interaction
            accepted_step = eta <= step_limit
            eta_used = eta
            if step_policy == "constant" or accepted_step:
                x, y, dual_product = x_new, y_new, dual_product_new
            if step_policy == "adaptive":
                reduction = (1.0 - (total_attempts + 1) ** (-reduction_exponent)) * step_limit
                growth = (1.0 + (total_attempts + 1) ** (-growth_exponent)) * eta
                eta = float(min(reduction, growth))
            if accepted_step or step_policy == "constant":
                break
        else:
            # numerical stagnation: keep the last point and stop
            status = "error"
            break

        k += 1
        sum_x += eta_used * x
        sum_y += eta_used * y
        sum_weight += eta_used

        if k == 1 or k % every == 0:
            if device == "gpu":
                x_orig = xp.asnumpy(x) * s
                y_eq = xp.asnumpy(y[:m_eq]) * r[:m_eq]
                y_ub = xp.asnumpy(y[m_eq:]) * r[m_eq:]
            else:
                x_orig, y_eq, y_ub = x * s, y[:m_eq] * r[:m_eq], y[m_eq:] * r[m_eq:]
            metrics = rec(k, x_orig, y_eq, y_ub)
            if converged(metrics, tol):
                status = "optimal"
                break
            if rec.elapsed() > time_limit:
                status = "time_limit"
                break

        # ---- restart check (adaptive criterion from PDLP)
        if restart != "none" and restart_every > 0 and k % restart_every == 0:
            gap = _normalized_gap(c_s, b_s, x, y)
            x_avg, y_avg = sum_x / sum_weight, sum_y / sum_weight
            gap_avg = _normalized_gap(c_s, b_s, x_avg, y_avg)
            if restart_to_average and gap_avg <= gap:
                cand_x, cand_y, cand_gap = x_avg, y_avg, gap_avg
            else:
                cand_x, cand_y, cand_gap = x, y, gap

            if restart == "fixed":
                triggered = True
            else:
                sufficient = cand_gap <= restart_sufficient * anchor_gap
                stalled = cand_gap <= restart_necessary * anchor_gap and cand_gap > last_gap
                too_long = (epoch_attempts >= restart_artificial * total_attempts
                            or (restart_max_epoch > 0 and epoch_attempts >= restart_max_epoch))
                triggered = sufficient or stalled or too_long

            if triggered:
                # update the primal weight from the distance travelled since the anchor
                if adaptive_weight:
                    pd = float(xp.linalg.norm(cand_x - anchor_x))
                    dd = float(xp.linalg.norm(cand_y - anchor_y))
                    if pd > 1e-15 and dd > 1e-15:
                        est = dd / pd
                        omega = float(np.exp(weight_smoothing * np.log(est)
                                             + (1.0 - weight_smoothing) * np.log(omega)))
                        omega = float(np.clip(omega, 1e-8, 1e8))
                x, y = cand_x.copy(), cand_y.copy()
                dual_product = At_s @ y
                sum_x.fill(0.0)
                sum_y.fill(0.0)
                sum_weight = 0.0
                anchor_x, anchor_y = x.copy(), y.copy()
                anchor_gap = cand_gap
                last_gap = cand_gap
                epoch_attempts = 0
                n_restarts += 1
                if verbose:
                    print(f"restart {n_restarts} at iter {k}, gap {cand_gap:.3e}, "
                          f"eta {eta:.3e}, omega {omega:.3e}")
            else:
                last_gap = gap

    if device == "gpu":
        x_orig = xp.asnumpy(x) * s
        y_eq = xp.asnumpy(y[:m_eq]) * r[:m_eq]
        y_ub = xp.asnumpy(y[m_eq:]) * r[m_eq:]
    else:
        x_orig = x * s
        y_eq = y[:m_eq] * r[:m_eq]
        y_ub = y[m_eq:] * r[m_eq:]
    return Result(
        x=x_orig, y_eq=y_eq, y_ub=y_ub, obj=float(lp.c @ x_orig), status=status,
        iters=k, time=rec.elapsed(), history=rec.history,
        extra={"restarts": n_restarts, "attempts": total_attempts,
               "step_size": eta, "primal_weight": omega,
               "precondition": precondition, "restart": restart,
               "device": device, "dtype": dtype},
    )
