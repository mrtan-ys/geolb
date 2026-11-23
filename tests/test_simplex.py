"""Independent acceptance and numerical edge cases for member A's solver."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

from geolb.metrics import kkt_metrics, converged
from geolb.problem import LPData
from geolb.solvers.simplex import solve


def lp(c, eq=(), be=(), ub=(), bu=(), lower=None, upper=None):
    c = np.array(c, float)
    n = len(c)
    return LPData(c, sp.csr_matrix(np.array(eq, float).reshape(-1, n)), np.array(be, float),
                  sp.csr_matrix(np.array(ub, float).reshape(-1, n)), np.array(bu, float),
                  np.zeros(n) if lower is None else np.array(lower, float),
                  np.full(n, np.inf) if upper is None else np.array(upper, float))


def assert_solution(problem, **opts):
    res = solve(problem, **opts)
    ref = linprog(problem.c, A_eq=problem.A_eq, b_eq=problem.b_eq,
                  A_ub=problem.A_ub, b_ub=problem.b_ub,
                  bounds=list(zip(problem.lb, problem.ub)), method='highs')
    assert ref.success, ref.message
    assert res.status == 'optimal', res.extra
    assert abs(res.obj - ref.fun) / (1 + abs(ref.fun)) < 1e-6
    assert converged(kkt_metrics(problem, res.x, res.y_eq, res.y_ub), 1e-6)
    assert res.x.shape == problem.c.shape
    assert all(np.isfinite(res.history[key]).all() for key in res.history)
    return res


@pytest.mark.parametrize('pricing', ['dantzig', 'bland'])
@pytest.mark.parametrize('problem', [
    lp([-2, -1], ub=[[1, 1]], bu=[4], lower=[1, 0], upper=[2, 5]),
    lp([1, -1], eq=[[1, 1]], be=[1], lower=[-np.inf, 0], upper=[np.inf, 3]),
    lp([-1, 1], eq=[[1, 1]], be=[2], lower=[-np.inf, -np.inf], upper=[3, np.inf]),
    lp([1], ub=[[-1]], bu=[-2]),
    lp([1, 2], eq=[[1, 1], [2, 2], [0, 0]], be=[1, 2, 0]),
    lp([2, -3], lower=[2, -1], upper=[2, 4]),
    lp([1, 0]),
    lp([1], eq=[[0]], be=[0]),
])
def test_bounds_phase_one_redundancy(problem, pricing):
    assert_solution(problem, pricing=pricing)


@pytest.mark.parametrize('problem', [
    lp([1], eq=[[1], [2]], be=[1, 3]),
    lp([1], ub=[[1], [-1]], bu=[1, -2]),
    lp([1], eq=[[0]], be=[1]),
    lp([1], lower=[2], upper=[1]),
])
def test_infeasible(problem):
    assert solve(problem).status == 'infeasible'


@pytest.mark.parametrize('problem', [lp([-1]), lp([-1, 0], eq=[[1, -1]], be=[0])])
def test_unbounded_uses_existing_status_contract(problem):
    res = solve(problem)
    assert res.status == 'error'
    assert res.extra['reason'] == 'unbounded'


def test_cycling_example_switches_to_bland():
    problem = lp([-10, 57, 9, 24],
                 ub=[[.5, -5.5, -2.5, 9], [.5, -1.5, -.5, 1], [1, 0, 0, 0]],
                 bu=[0, 0, 1])
    res = assert_solution(problem, degeneracy_limit=8, max_iter=100)
    assert res.extra['bland_fallbacks'] == 1
    assert res.extra['degenerate_pivots'] >= 8
    assert res.obj == pytest.approx(-1)


@pytest.mark.parametrize('seed', range(20))
def test_random_feasible_bounded_problems(seed):
    rng = np.random.default_rng(seed)
    n = 8
    point = rng.uniform(-1, 2, n)
    Aeq, Aub = rng.normal(size=(3, n)), rng.normal(size=(6, n))
    problem = lp(rng.normal(size=n), Aeq, Aeq @ point, Aub,
                 Aub @ point + rng.uniform(.1, 2, 6), point - 2, point + 2)
    assert_solution(problem)


def test_warm_start_and_invalid_start_fallback():
    problem = lp([-2, -1], ub=[[1, 1], [1, 0]], bu=[4, 2])
    cold = assert_solution(problem)
    changed = replace(problem, c=problem.c * 1.01)
    warm = assert_solution(changed, basis=cold.extra['basis'])
    assert warm.extra['warm_start_accepted']
    assert warm.iters == 0
    assert not assert_solution(changed, basis={}).extra['warm_start_accepted']
    changed_rhs = replace(problem, b_ub=np.array([1., 2.]))
    assert not assert_solution(changed_rhs, basis=cold.extra['basis']).extra['warm_start_accepted']


@pytest.mark.parametrize('kwargs,status', [({'max_iter': 0}, 'max_iter'),
                                          ({'time_limit': 0}, 'time_limit'),
                                          ({'max_iter': 1}, 'max_iter')])
def test_limits_return_original_variables(kwargs, status):
    problem = lp([-2, -1], ub=[[1, 1], [1, 0]], bu=[4, 2])
    res = solve(problem, **kwargs)
    assert res.status == status
    assert res.x.shape == (2,)
    assert res.obj == pytest.approx(problem.c @ res.x)
    assert res.time >= 0 and res.history['iter'][-1] == res.iters
    assert res.iters <= kwargs.get('max_iter', 1000)


def test_options_reject_typographical_errors():
    with pytest.raises(ValueError, match='unknown'):
        solve(lp([1]), pricng='bland')
    with pytest.raises(ValueError, match='pricing must'):
        solve(lp([1]), pricing='other')
