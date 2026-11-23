"""HiGHS reference solvers (dual simplex, interior point, PDLP) behind the common interface."""

from __future__ import annotations

import time

import highspy
import numpy as np
import scipy.sparse as sp

from geolb.problem import LPData, Result

_STATUS = {
    "Optimal": "optimal",
    "Time limit reached": "time_limit",
    "Iteration limit reached": "max_iter",
    "Infeasible": "infeasible",
}


def _to_highs(lp: LPData) -> highspy.HighsLp:
    A = sp.vstack([lp.A_eq, lp.A_ub]).tocsc()
    model = highspy.HighsLp()
    model.num_col_, model.num_row_ = A.shape[1], A.shape[0]
    model.col_cost_ = lp.c
    model.col_lower_, model.col_upper_ = lp.lb, lp.ub
    model.row_lower_ = np.concatenate([lp.b_eq, np.full(lp.m_ub, -np.inf)])
    model.row_upper_ = np.concatenate([lp.b_eq, lp.b_ub])
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = A.indptr, A.indices, A.data
    return model


def solve_highs(lp: LPData, method: str = "simplex", tol: float = 1e-6,
                time_limit: float = 600.0, threads: int | None = None, **_) -> Result:
    """method: 'simplex' (HiGHS chooses dual simplex for LP), 'ipm' (no crossover) or 'pdlp'."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("solver", method)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("primal_feasibility_tolerance", tol)
    h.setOptionValue("dual_feasibility_tolerance", tol)
    if method == "ipm":
        h.setOptionValue("run_crossover", "off")
        h.setOptionValue("ipm_optimality_tolerance", tol)
    if method == "pdlp":
        h.setOptionValue("pdlp_d_gap_tol", tol)
    if threads is not None:
        h.setOptionValue("threads", int(threads))
    h.passModel(_to_highs(lp))
    t0 = time.perf_counter()
    h.run()
    elapsed = time.perf_counter() - t0
    sol, info = h.getSolution(), h.getInfo()
    row_dual = np.asarray(sol.row_dual)
    iters = {"simplex": info.simplex_iteration_count, "ipm": info.ipm_iteration_count,
             "pdlp": info.pdlp_iteration_count}[method]
    return Result(
        x=np.asarray(sol.col_value), y_eq=row_dual[:lp.m_eq], y_ub=row_dual[lp.m_eq:],
        obj=float(info.objective_function_value),
        status=_STATUS.get(h.modelStatusToString(h.getModelStatus()), "error"),
        iters=int(iters), time=elapsed, extra={"solver": f"highs-{method}"},
    )


def reference_objective(lp: LPData, time_limit: float = 3600.0) -> float:
    """Optimal objective from HiGHS simplex, used to check the accuracy of our solvers."""
    res = solve_highs(lp, "simplex", tol=1e-9, time_limit=time_limit)
    if res.status != "optimal":
        raise RuntimeError(f"HiGHS did not reach optimality: {res.status}")
    return res.obj
