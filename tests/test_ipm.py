"""IPM-specific numerical and interface regressions; no shared test changes."""

import numpy as np
import pytest
import scipy.sparse as sp

from geolb.baselines import reference_objective
from geolb.generator import sized_instance
from geolb.metrics import converged, kkt_metrics
from geolb.problem import LPData
from geolb.solvers import ipm

from test_framework import textbook_lp


def assert_optimal(lp, result, tol=1e-7):
    assert result.status == "optimal", result.extra
    assert result.x.shape == (lp.n,)
    assert result.y_eq.shape == (lp.m_eq,)
    assert result.y_ub.shape == (lp.m_ub,)
    assert converged(kkt_metrics(lp, result.x, result.y_eq, result.y_ub), tol)
    ref = reference_objective(lp)
    assert abs(result.obj - ref) / (1 + abs(ref)) < 10 * tol
    assert result.obj == pytest.approx(lp.c @ result.x)


@pytest.mark.parametrize("options", [
    {}, {"corrector": False}, {"sigma": 0.1}, {"corrector": False, "sigma": 0.1},
    {"ordering": "COLAMD"}, {"fraction_to_boundary": 0.9},
])
def test_ipm_options_and_history(options, capsys):
    lp = textbook_lp()
    result = ipm.solve(lp, tol=1e-7, **options)
    assert_optimal(lp, result)
    assert capsys.readouterr().out == ""
    assert result.history["iter"] == list(range(result.iters + 1))
    assert np.all(np.diff(result.history["time"]) >= 0)
    # Starting point plus one factorization per iteration, shared by both directions.
    assert result.extra["factorizations"] == result.iters + 1
    assert result.extra["returned_iter"] == result.iters


@pytest.mark.parametrize("seed", range(5))
def test_ipm_seeded_kkt_and_dual_sign(seed):
    lp = sized_instance("S", seed)
    result = ipm.solve(lp, tol=1e-7)
    assert_optimal(lp, result)
    assert np.max(result.y_ub) <= 1e-7


def test_ipm_mixed_bounds_and_free_variables():
    # x0 shifted, x1 upper-only, x2 free, x3 fixed, x4 two-sided.
    lp = LPData(
        c=np.array([1., -2., 0.5, 7., -1.]),
        A_eq=sp.csr_matrix([[1., 1., 1., 0., 0.]]), b_eq=np.array([0.]),
        A_ub=sp.csr_matrix([[1., 0., 0., 0., 1.]]), b_ub=np.array([4.]),
        lb=np.array([1., -np.inf, -np.inf, 2., -2.]),
        ub=np.array([np.inf, 3., np.inf, 2., 4.]),
    )
    result = ipm.solve(lp, tol=1e-7)
    assert_optimal(lp, result)
    np.testing.assert_allclose(result.x, [1., 3., -4., 2., 3.], atol=1e-5)


def test_ipm_redundant_equalities():
    lp = LPData(c=np.array([1., 2.]),
                A_eq=sp.csr_matrix([[1., 1.], [2., 2.], [0., 0.]]),
                b_eq=np.array([1., 2., 0.]),
                A_ub=sp.csr_matrix((0, 2)), b_ub=np.zeros(0),
                lb=np.zeros(2), ub=np.full(2, np.inf))
    assert_optimal(lp, ipm.solve(lp, tol=1e-7))


@pytest.mark.parametrize("cost", [0., 1.])
def test_ipm_no_constraint_rows(cost):
    lp = LPData(c=np.array([cost]), A_eq=sp.csr_matrix((0, 1)), b_eq=np.zeros(0),
                A_ub=sp.csr_matrix((0, 1)), b_ub=np.zeros(0),
                lb=np.array([2.]), ub=np.array([np.inf]))
    assert_optimal(lp, ipm.solve(lp, tol=1e-7))


def test_ipm_all_variables_fixed():
    lp = textbook_lp()
    lp.lb = lp.ub = np.array([2., 6.])
    assert_optimal(lp, ipm.solve(lp, tol=1e-7))


@pytest.mark.parametrize("kind", ["bounds", "empty_equality"])
def test_ipm_trivial_infeasibility(kind):
    lp = textbook_lp()
    if kind == "bounds":
        lp.lb[0], lp.ub[0] = 2., 1.
    else:
        lp.A_eq, lp.b_eq = sp.csr_matrix((1, 2)), np.ones(1)
    result = ipm.solve(lp)
    assert result.status == "infeasible"
    assert result.extra["message"]


@pytest.mark.parametrize("limit, status", [
    ({"max_iter": 0}, "max_iter"), ({"max_iter": 1}, "max_iter"),
    ({"time_limit": 0}, "time_limit"),
])
def test_ipm_resource_limits_return_recorded_best(limit, status):
    lp = textbook_lp()
    result = ipm.solve(lp, **limit)
    assert result.status == status
    assert result.iters <= limit.get("max_iter", 0)
    history = result.history
    errors = np.maximum.reduce([history[k] for k in ("primal_res", "dual_res", "gap")])
    final = kkt_metrics(lp, result.x, result.y_eq, result.y_ub)
    assert max(final[k] for k in ("primal_res", "dual_res", "gap")) == pytest.approx(min(errors))
    if result.iters == 0:
        assert result.extra["factorizations"] == 0


def test_ipm_deadline_after_factorization(monkeypatch):
    # Deterministically exhaust the solver clock inside the first LU call.
    real_splu = ipm.splu
    expired = False

    def slow_factor(*args, **kwargs):
        nonlocal expired
        lu = real_splu(*args, **kwargs)
        expired = True
        return lu

    monkeypatch.setattr(ipm, "splu", slow_factor)
    monkeypatch.setattr(ipm.Recorder, "elapsed", lambda self: 2.0 if expired else 0.0)
    result = ipm.solve(textbook_lp(), time_limit=1.)
    assert result.status == "time_limit"
    assert result.iters == 0
    assert result.extra["factorizations"] == 1
    assert result.history["iter"] == [0]


def test_ipm_factorization_failure_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("test singularity")

    monkeypatch.setattr(ipm, "splu", fail)
    result = ipm.solve(textbook_lp())
    assert result.status == "error"
    assert "test singularity" in result.extra["message"]
    assert np.all(np.isfinite(result.x))


@pytest.mark.parametrize("options", [{"sigma": 1.}, {"fraction_to_boundary": 0.},
                                    {"max_iter": -1}, {"time_limit": -1},
                                    {"regularization": -1}, {"refinement_steps": -1},
                                    {"ordering": "bad"}, {"tol": float("nan")}])
def test_ipm_invalid_options(options):
    with pytest.raises(ValueError):
        ipm.solve(textbook_lp(), **options)


def test_ipm_unknown_option():
    with pytest.raises(TypeError, match="unknown IPM options"):
        ipm.solve(textbook_lp(), corector=False)
