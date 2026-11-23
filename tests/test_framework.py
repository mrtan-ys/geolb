"""Checks for the instance builder, the shared metrics and the HiGHS baselines."""

import numpy as np
import pytest
import scipy.sparse as sp

from geolb.baselines import solve_highs
from geolb.generator import sized_instance
from geolb.metrics import kkt_metrics
from geolb.problem import LPData


def textbook_lp() -> LPData:
    """max 3x1 + 5x2 s.t. x1 <= 4, 2x2 <= 12, 3x1 + 2x2 <= 18 (optimum 36 at (2, 6))."""
    return LPData(
        c=np.array([-3.0, -5.0]),
        A_eq=sp.csr_matrix((0, 2)), b_eq=np.zeros(0),
        A_ub=sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]])),
        b_ub=np.array([4.0, 12.0, 18.0]),
        lb=np.zeros(2), ub=np.full(2, np.inf),
    )


@pytest.mark.parametrize("method", ["simplex", "ipm", "pdlp"])
def test_highs_textbook(method):
    lp = textbook_lp()
    res = solve_highs(lp, method)
    assert res.status == "optimal"
    assert res.obj == pytest.approx(-36.0, rel=1e-5)
    k = kkt_metrics(lp, res.x, res.y_eq, res.y_ub)
    assert max(k["primal_res"], k["dual_res"], k["gap"]) < 1e-5


def test_instance_structure_and_reference():
    lp = sized_instance("S", seed=0)
    meta = lp.meta
    assert lp.n == meta["nx"] + meta["ny"] + meta["ns"]
    assert lp.m_eq == meta["J"] * meta["T"] + meta["B"]
    assert lp.m_ub == meta["N"] * meta["T"]
    res = solve_highs(lp, "simplex")
    assert res.status == "optimal"
    unserved = res.x[meta["nx"] + meta["ny"]:].sum()
    assert unserved < 1e-6 * lp.b_eq.sum()  # capacity is sufficient, so all demand is served


def test_save_load_roundtrip(tmp_path):
    lp = sized_instance("XS", seed=1)
    lp.save(tmp_path / "xs.npz")
    lp2 = LPData.load(tmp_path / "xs.npz")
    assert np.array_equal(lp.c, lp2.c)
    assert (lp.A_eq != lp2.A_eq).nnz == 0 and (lp.A_ub != lp2.A_ub).nnz == 0
    assert lp2.meta["N"] == lp.meta["N"] and np.array_equal(lp2.meta["pair_i"], lp.meta["pair_i"])
