"""Every solver must match HiGHS on small instances. Skipped until the solver is implemented."""

import pytest

from geolb.baselines import reference_objective
from geolb.generator import sized_instance
from geolb.metrics import kkt_metrics
from geolb.solvers import OURS, SOLVERS

from test_framework import textbook_lp

TOL = {"simplex": 1e-6, "ipm": 1e-6, "pdhg": 1e-6, "admm": 1e-4}


@pytest.mark.parametrize("name", OURS)
@pytest.mark.parametrize("case", ["textbook", "XS", "S"])
def test_matches_highs(name, case):
    lp = textbook_lp() if case == "textbook" else sized_instance(case, seed=0)
    ref = reference_objective(lp)
    try:
        res = SOLVERS[name](lp, tol=TOL[name], time_limit=120)
    except NotImplementedError:
        pytest.skip(f"{name} not implemented")
    assert res.status == "optimal"
    assert abs(res.obj - ref) / (1 + abs(ref)) < 10 * TOL[name]
    k = kkt_metrics(lp, res.x, res.y_eq, res.y_ub)
    assert k["primal_res"] < 10 * TOL[name]
