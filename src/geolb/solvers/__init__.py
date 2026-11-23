"""Solver registry: every entry has the signature solve(lp, tol, max_iter, time_limit, **opts)."""

from functools import partial

from geolb.baselines import solve_highs
from geolb.solvers import admm, ipm, pdhg, simplex

SOLVERS = {
    "simplex": simplex.solve,
    "ipm": ipm.solve,
    "pdhg": pdhg.solve,
    "admm": admm.solve,
    "highs-simplex": partial(solve_highs, method="simplex"),
    "highs-ipm": partial(solve_highs, method="ipm"),
    "highs-pdlp": partial(solve_highs, method="pdlp"),
}

OURS = ["simplex", "ipm", "pdhg", "admm"]
