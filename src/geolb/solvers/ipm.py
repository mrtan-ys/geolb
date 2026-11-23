"""Sparse infeasible-start Mehrotra predictor-corrector (member B).

Options (all passed through solve(**opts)):
    corrector=True: include the second-order dx_aff * dz_aff correction.
        False keeps the centering term, omitting only that correction.
    sigma=None: use (mu_aff / mu)**3; a number in [0, 1) fixes sigma.
    fraction_to_boundary=0.99: primal and dual positivity safeguard.
    ordering="MMD_AT_PLUS_A": SuperLU column ordering; also accepts COLAMD,
        MMD_ATA and NATURAL for ordering experiments.
    regularization=1e-8: diagonal shift of the equilibrated normal matrix
        ONLY if its unregularized factorization fails; 0 disables fallback.
    refinement_steps=2: residual corrections against the unregularized system.
    verbose=False: print one short line per recorded iterate when enabled.

Bounds are converted locally (shifts, upper-bound rows, free-variable splits,
fixed-variable elimination), and inequalities receive nonnegative slacks.
One sparse LU factorization of A diag(x/z) A.T is reused for both directions.
Mehrotra's least-squares starting point is shifted into the positive orthant.
Only Recorder/converged on the ORIGINAL LP determine successful termination.

This is a feasible-problem solver, not a homogeneous self-dual embedding:
only contradictory bounds/constant rows are certified infeasible. Other
failures return error or the resource-limit status, never a guessed certificate.
A running SuperLU call cannot be interrupted; the deadline is checked around
factorizations and direction solves. No external LP solver is used.

Reference: S. Mehrotra, SIAM J. Optimization 2(4), 575-601 (1992),
https://doi.org/10.1137/0802028. See the project report for derivations and experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from geolb.metrics import Recorder, converged
from geolb.problem import LPData, Result


class _Infeasible(ValueError):
    """A contradiction found during the local standard-form conversion."""


@dataclass
class _StandardForm:
    A: sp.csc_matrix
    b: np.ndarray
    c: np.ndarray
    shift: np.ndarray
    transform: sp.csr_matrix
    rows: np.ndarray
    total_rows: int

    def original(self, x, y, lp):
        primal = self.shift + self.transform @ x[:self.transform.shape[1]]
        dual = np.zeros(self.total_rows)
        dual[self.rows] = y
        return primal, dual[:lp.m_eq], dual[lp.m_eq:lp.m_eq + lp.m_ub]


def _standard_form(lp: LPData) -> _StandardForm:
    """Represent original x as shift + transform @ v, where v >= 0."""
    if (np.any(np.isnan(lp.lb)) or np.any(np.isnan(lp.ub))
            or not all(np.all(np.isfinite(a)) for a in
                       (lp.c, lp.b_eq, lp.b_ub, lp.A_eq.data, lp.A_ub.data))):
        raise ValueError("LP coefficients must be finite and bounds must not be NaN")
    if np.any(lp.lb > lp.ub) or np.any(np.isposinf(lp.lb)) or np.any(np.isneginf(lp.ub)):
        raise _Infeasible("contradictory variable bounds")
    lower, upper = np.isfinite(lp.lb), np.isfinite(lp.ub)
    fixed = lower & upper & (lp.lb == lp.ub)
    lo = np.flatnonzero(lower & ~fixed)
    hi = np.flatnonzero(~lower & upper)
    free = np.flatnonzero(~lower & ~upper)
    cols = np.concatenate([lo, hi, free, free])
    signs = np.concatenate([np.ones(lo.size), -np.ones(hi.size),
                            np.ones(free.size), -np.ones(free.size)])
    transform = sp.csr_matrix((signs, (cols, np.arange(cols.size))),
                              shape=(lp.n, cols.size))
    shift = np.where(lower, lp.lb, np.where(upper, lp.ub, 0.0))
    original_A = sp.vstack([lp.A_eq, lp.A_ub], format="csr")
    A = original_A @ transform
    b = np.concatenate([lp.b_eq, lp.b_ub]) - original_A @ shift
    # Only variables with both finite bounds need an extra upper-bound row.
    bounded = np.flatnonzero(upper[lo])
    bound_A = sp.csr_matrix((np.ones(bounded.size),
                             (np.arange(bounded.size), bounded)),
                            shape=(bounded.size, cols.size))
    A = sp.vstack([A, bound_A], format="csr")
    b = np.concatenate([b, lp.ub[lo[bounded]] - lp.lb[lo[bounded]]])
    n_slack = lp.m_ub + bounded.size
    slack = sp.vstack([sp.csr_matrix((lp.m_eq, n_slack)), sp.eye(n_slack)], format="csr")
    A = sp.hstack([A, slack], format="csr")
    A.eliminate_zeros()
    nonempty = np.diff(A.indptr) != 0
    if np.any(b[~nonempty] != 0):
        raise _Infeasible("an empty equality row has a nonzero right-hand side")
    return _StandardForm(A[nonempty].tocsc(), b[nonempty],
                         np.concatenate([transform.T @ lp.c, np.zeros(n_slack)]),
                         shift, transform, np.flatnonzero(nonempty), A.shape[0])


class _NormalEquations:
    """Equilibrate and factor once, then reuse for several right-hand sides."""

    def __init__(self, A, diagonal, ordering, regularization, refinement_steps, extra):
        self.matrix = (A.multiply(diagonal) @ A.T).tocsc()
        self.refinement_steps = refinement_steps
        self.extra = extra
        self.scale = 1.0 / np.sqrt(np.maximum(self.matrix.diagonal(), np.finfo(float).tiny))
        scaled = (sp.diags(self.scale) @ self.matrix @ sp.diags(self.scale)).tocsc()
        if not np.all(np.isfinite(scaled.data)):
            raise FloatingPointError("nonfinite normal matrix")
        extra["factorizations"] += 1
        try:
            self.lu = splu(scaled, permc_spec=ordering)
        except RuntimeError:
            if regularization == 0:
                raise
            extra["factorizations"] += 1
            extra["regularized_factorizations"] += 1
            self.lu = splu(scaled + regularization * sp.eye(A.shape[0], format="csc"),
                           permc_spec=ordering)
        extra["max_factor_nnz"] = max(extra["max_factor_nnz"], self.lu.L.nnz + self.lu.U.nnz)

    def solve(self, rhs):
        self.extra["linear_solves"] += 1
        answer = self.scale * self.lu.solve(self.scale * rhs)
        residual = rhs - self.matrix @ answer
        for _ in range(self.refinement_steps):
            if np.linalg.norm(residual, np.inf) <= 1e-10 * (1 + np.linalg.norm(rhs, np.inf)):
                break
            candidate = answer + self.scale * self.lu.solve(self.scale * residual)
            new_residual = rhs - self.matrix @ candidate
            if np.linalg.norm(new_residual, np.inf) >= np.linalg.norm(residual, np.inf):
                break
            self.extra["refinements"] += 1
            answer, residual = candidate, new_residual
        if not np.all(np.isfinite(answer)):
            raise FloatingPointError("nonfinite normal-equation solution")
        return answer


def _positive_start(A, b, c, factor):
    """Least-squares estimates, nonnegative shifts, then complementarity shifts."""
    if A.shape[0]:
        system = factor(np.ones(c.size))
        x = A.T @ system.solve(b)
        y = system.solve(A @ c)
        z = c - A.T @ y
    else:
        x, y, z = np.ones(c.size), np.zeros(0), c.copy()
    x += max(0.0, -1.5 * float(x.min()))
    z += max(0.0, -1.5 * float(z.min()))
    if x.min() == 0:
        x += 1.0
    if z.min() == 0:
        z += 1.0
    product = float(x @ z)
    x_shift, z_shift = 0.5 * product / z.sum(), 0.5 * product / x.sum()
    return x + x_shift, y, z + z_shift


def _step(v, dv, fraction=1.0):
    negative = dv < 0
    if not np.any(negative):
        return 1.0
    return min(1.0, fraction * float(np.min(-v[negative] / dv[negative])))


def solve(lp: LPData, tol: float = 1e-6, max_iter: int = 10**6, time_limit: float = 600.0,
          **opts) -> Result:
    corrector = opts.pop("corrector", True)
    sigma_fixed = opts.pop("sigma", None)
    fraction = opts.pop("fraction_to_boundary", 0.99)
    ordering = opts.pop("ordering", "MMD_AT_PLUS_A")
    regularization = opts.pop("regularization", 1e-8)
    refinement_steps = opts.pop("refinement_steps", 2)
    verbose = opts.pop("verbose", False)
    if opts:
        raise TypeError(f"unknown IPM options: {', '.join(sorted(opts))}")
    if not isinstance(corrector, (bool, np.bool_)) or not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("corrector and verbose must be booleans")
    if not np.isfinite(tol) or tol <= 0 or np.isnan(time_limit) or time_limit < 0:
        raise ValueError("tol must be positive and finite; time_limit must be nonnegative")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    if not 0 < fraction < 1 or (sigma_fixed is not None and not 0 <= sigma_fixed < 1):
        raise ValueError("fraction_to_boundary must be in (0, 1); sigma must be None or in [0, 1)")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be nonnegative and finite")
    if not isinstance(refinement_steps, (int, np.integer)) or refinement_steps < 0:
        raise ValueError("refinement_steps must be a nonnegative integer")
    if ordering not in {"NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"}:
        raise ValueError("unsupported SuperLU ordering")

    rec = Recorder(lp)
    extra = dict(factorizations=0, regularized_factorizations=0, linear_solves=0,
                 refinements=0, max_factor_nnz=0, returned_iter=0)
    primal = np.minimum(np.maximum(np.zeros(lp.n), lp.lb), lp.ub)
    best = (primal, np.zeros(lp.m_eq), np.zeros(lp.m_ub))
    best_error = float("inf")
    iters = 0

    def record(k, point):
        nonlocal best, best_error
        m = rec(k, *point)
        errors = [m["primal_res"], m["dual_res"], m["gap"]]
        error = max(errors) if np.all(np.isfinite(errors)) else float("inf")
        if np.isfinite(error) and error < best_error:
            best, best_error = tuple(v.copy() for v in point), error
            extra["returned_iter"] = k
        if verbose:
            print(f"ipm iter={k} obj={m['pobj']:.9g} kkt={error:.3e}")
        return np.isfinite(error) and converged(m, tol)

    def result(status):
        return Result(x=best[0], y_eq=best[1], y_ub=best[2], obj=float(lp.c @ best[0]),
                      status=status, iters=iters, time=rec.elapsed(), history=rec.history,
                      extra=extra)

    def check_time():
        if rec.elapsed() >= time_limit:
            raise TimeoutError

    try:
        check_time()
        standard = _standard_form(lp)
        A, b, c = standard.A, standard.b, standard.c
        extra.update(standard_n=c.size, standard_m=b.size)
        if not c.size or max_iter == 0:
            done = record(0, best)
            check_time()
            return result("optimal" if done else "max_iter")

        def factor(diagonal):
            check_time()
            system = _NormalEquations(A, diagonal, ordering, regularization, refinement_steps, extra)
            check_time()
            return system

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x, y, z = _positive_start(A, b, c, factor)
            done = record(0, standard.original(x, y, lp))
            check_time()
            if done:
                return result("optimal")
            for k in range(1, max_iter + 1):
                check_time()
                rp, rd = b - A @ x, c - A.T @ y - z
                diagonal, mu = x / z, float(x @ z) / c.size
                system = factor(diagonal) if b.size else None

                def direction(rc):
                    # A dx=rp, A.T dy+dz=rd, Z dx+X dz=rc imply
                    # (A D A.T) dy = rp - A (rc/z - D rd).
                    check_time()
                    v = rc / z - diagonal * rd
                    dy = system.solve(rp - A @ v) if system is not None else np.zeros(0)
                    dz = rd - A.T @ dy
                    dx = rc / z - diagonal * dz
                    check_time()
                    return dx, dy, dz

                if corrector or sigma_fixed is None:
                    dx_aff, _, dz_aff = direction(-x * z)
                    mu_aff = float((x + _step(x, dx_aff) * dx_aff)
                                   @ (z + _step(z, dz_aff) * dz_aff)) / c.size
                    sigma = float(np.clip(mu_aff / mu, 0.0, 1.0)) ** 3
                else:
                    sigma = sigma_fixed
                if sigma_fixed is not None:
                    sigma = sigma_fixed
                rc = -x * z + sigma * mu
                if corrector:
                    rc -= dx_aff * dz_aff
                dx, dy, dz = direction(rc)
                ap, ad = _step(x, dx, fraction), _step(z, dz, fraction)
                new_x, new_y, new_z = x + ap * dx, y + ad * dy, z + ad * dz
                if (not all(np.all(np.isfinite(v)) for v in (new_x, new_y, new_z))
                        or np.any(new_x <= 0) or np.any(new_z <= 0)):
                    raise FloatingPointError("lost positivity or a finite iterate")
                x, y, z = new_x, new_y, new_z
                iters = k
                done = record(k, standard.original(x, y, lp))
                check_time()
                if done:
                    return result("optimal")
        return result("max_iter")
    except TimeoutError:
        if not rec.history["iter"]:
            record(0, best)
        return result("time_limit")
    except _Infeasible as exc:
        extra["message"] = str(exc)
        record(0, best)
        return result("infeasible")
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        extra["message"] = str(exc)
        if not rec.history["iter"]:
            record(0, best)
        return result("error")
