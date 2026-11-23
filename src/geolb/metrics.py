"""Shared optimality measures. Every solver must report convergence with these."""

from __future__ import annotations

import numpy as np

from geolb.problem import LPData


def kkt_metrics(lp: LPData, x: np.ndarray, y_eq: np.ndarray | None = None,
                y_ub: np.ndarray | None = None) -> dict:
    """Relative primal residual, dual residual and duality gap (PDLP-style, l2 norms).

    primal: ||(A_eq x - b_eq, (A_ub x - b_ub)_+, bound violation)|| / (1 + ||b||)
    dual:   norm of the part of r = c - A^T y that bound multipliers cannot absorb,
            plus the violation of y_ub <= 0, divided by (1 + ||c||)
    gap:    |c^T x - dual objective| / (1 + |c^T x| + |dual objective|)

    If no dual vector is given, only the primal residual and objective are returned.
    """
    b_norm = np.linalg.norm(np.concatenate([lp.b_eq, lp.b_ub]))
    r_eq = lp.A_eq @ x - lp.b_eq
    r_ub = np.maximum(lp.A_ub @ x - lp.b_ub, 0.0)
    r_bd = np.maximum(lp.lb - x, 0.0) + np.maximum(x - lp.ub, 0.0)
    primal = np.sqrt(r_eq @ r_eq + r_ub @ r_ub + r_bd @ r_bd) / (1.0 + b_norm)
    pobj = float(lp.c @ x)
    out = {"primal_res": float(primal), "pobj": pobj,
           "dual_res": float("nan"), "dobj": float("nan"), "gap": float("nan")}
    if y_eq is None or y_ub is None:
        return out

    y_ub_feas = np.minimum(y_ub, 0.0)
    r = lp.c - lp.A_eq.T @ y_eq - lp.A_ub.T @ y_ub_feas
    lb_fin, ub_fin = np.isfinite(lp.lb), np.isfinite(lp.ub)
    z_l = np.where(lb_fin, np.maximum(r, 0.0), 0.0)
    z_u = np.where(ub_fin, np.maximum(-r, 0.0), 0.0)
    r_dual = r - z_l + z_u
    sign_viol = np.maximum(y_ub, 0.0)
    dual = np.sqrt(r_dual @ r_dual + sign_viol @ sign_viol) / (1.0 + np.linalg.norm(lp.c))
    dobj = float(lp.b_eq @ y_eq + lp.b_ub @ y_ub_feas
                 + np.where(lb_fin, lp.lb, 0.0) @ z_l - np.where(ub_fin, lp.ub, 0.0) @ z_u)
    gap = abs(pobj - dobj) / (1.0 + abs(pobj) + abs(dobj))
    out.update(dual_res=float(dual), dobj=dobj, gap=float(gap))
    return out


def converged(metrics: dict, tol: float) -> bool:
    return max(metrics["primal_res"], metrics["dual_res"], metrics["gap"]) <= tol


class Recorder:
    """Uniform convergence history for every solver (used by make_figures.py).

    Usage inside a solver:
        rec = Recorder(lp)
        for k in range(max_iter):
            ...
            if k % every == 0:
                m = rec(k, x, y_eq, y_ub)          # appends one row, returns the metrics
                if converged(m, tol): break
        return Result(..., history=rec.history)

    history keys: iter, time (seconds since Recorder creation), primal_res, dual_res, gap, pobj.
    Time spent inside kkt_metrics is excluded from the reported time.
    """

    KEYS = ("iter", "time", "primal_res", "dual_res", "gap", "pobj")

    def __init__(self, lp: LPData):
        import time

        self._lp, self._clock = lp, time.perf_counter
        self._start, self._overhead = self._clock(), 0.0
        self.history = {key: [] for key in self.KEYS}

    def elapsed(self) -> float:
        """Solver time so far, excluding metric evaluation."""
        return self._clock() - self._start - self._overhead

    def __call__(self, it: int, x, y_eq=None, y_ub=None) -> dict:
        t_solver = self.elapsed()
        t0 = self._clock()
        m = kkt_metrics(self._lp, x, y_eq, y_ub)
        self._overhead += self._clock() - t0
        row = {"iter": it, "time": t_solver, **m}
        for key in self.KEYS:
            self.history[key].append(row[key])
        return m
