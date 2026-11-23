"""ADMM-specific checks beyond the shared objective/feasibility smoke tests."""

import numpy as np
import pytest
import scipy.sparse as sp

from geolb.baselines import reference_objective
from geolb.generator import sized_instance
from geolb.metrics import converged, kkt_metrics
from geolb.problem import LPData
from geolb.solvers.admm import solve
from test_framework import textbook_lp


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("scaling", [False, True])
def test_textbook_full_kkt_and_factor_cache(adaptive, scaling):
    lp = textbook_lp()
    r = solve(lp, tol=1e-6, rho_adapt=adaptive, scaling=scaling, linear_system="kkt")
    assert r.status == "optimal"
    assert converged(kkt_metrics(lp, r.x, r.y_eq, r.y_ub), 1e-6)
    assert r.obj == pytest.approx(-36, rel=1e-5)
    assert np.max(r.y_ub) <= 1e-10
    assert r.extra["factorizations"] == 1 + r.extra["rho_updates"]
    if not adaptive:
        assert r.extra["factorizations"] == 1


def test_schur_matches_augmented_iterations():
    lp = sized_instance("XS", seed=2)
    opts = dict(max_iter=101, every=20, tol=1e-12, rho_adapt=False)
    a = solve(lp, linear_system="kkt", **opts)
    b = solve(lp, linear_system="schur", **opts)
    np.testing.assert_allclose(a.x, b.x, atol=1e-8)
    np.testing.assert_allclose(a.y_eq, b.y_eq, atol=1e-8)
    np.testing.assert_allclose(a.y_ub, b.y_ub, atol=1e-8)


def test_scaled_nonzero_bounds_and_free_variable():
    # x0 + 100 x1 = 200, x0 free, -1 <= x1 <= 3; optimum (300, -1).
    lp = LPData(c=np.array([-2.0, 0.5]),
                A_eq=sp.csr_matrix([[1.0, 100.0]]), b_eq=np.array([200.0]),
                A_ub=sp.csr_matrix((0, 2)), b_ub=np.empty(0),
                lb=np.array([-np.inf, -1.0]), ub=np.array([np.inf, 3.0]))
    r = solve(lp, tol=1e-7)
    assert r.status == "optimal"
    assert converged(kkt_metrics(lp, r.x, r.y_eq, r.y_ub), 1e-7)
    assert r.obj == pytest.approx(reference_objective(lp), rel=1e-6)
    np.testing.assert_allclose(r.x, [300, -1], atol=1e-3)


def test_bound_only_problem():
    lp = LPData(c=np.array([-1.0, 2.0]),
                A_eq=sp.csr_matrix((0, 2)), b_eq=np.empty(0),
                A_ub=sp.csr_matrix((0, 2)), b_ub=np.empty(0),
                lb=np.array([0.0, -2.0]), ub=np.array([3.0, 1.0]))
    r = solve(lp, tol=1e-7)
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [3, -2], atol=1e-6)


@pytest.mark.parametrize("budget", [0, 7])
def test_iteration_budget_and_last_history(budget):
    lp = textbook_lp()
    r = solve(lp, max_iter=budget, every=50, tol=1e-12)
    assert r.status == "max_iter"
    assert r.iters == budget
    assert r.history["iter"][-1] == budget
    assert r.history["pobj"][-1] == pytest.approx(r.obj)


def test_zero_time_budget():
    r = solve(textbook_lp(), time_limit=0)
    assert r.status == "time_limit" and r.iters == 0
    assert r.extra["factorizations"] == 0


@pytest.mark.parametrize("opts", [{"rho": 0}, {"alpha": 2}, {"sigma": 0},
                                 {"every": 0}, {"linear_system": "invalid"}])
def test_invalid_options(opts):
    with pytest.raises(ValueError):
        solve(textbook_lp(), **opts)


def test_unknown_options_fail_loudly():
    with pytest.raises(TypeError, match="Unknown ADMM options"):
        solve(textbook_lp(), rho_adpat=False)
