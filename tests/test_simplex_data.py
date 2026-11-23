"""Checks for member A's data audit and controlled price-perturbation experiment."""
import shutil
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geolb.generator import sized_instance
ROOT = Path(__file__).resolve().parents[1]
# Load command-line modules by path: both pytest and python -m pytest must work.
audit = runpy.run_path(str(ROOT / 'scripts/audit_simplex_data.py'))['audit']
perturb_prices = runpy.run_path(str(ROOT / 'scripts/run_simplex_study.py'))['perturb_prices']


def test_price_perturbation_changes_only_energy_costs():
    lp = sized_instance('XS', seed=3)
    original = lp.c.copy()
    zero = perturb_prices(lp, 0, 2)
    assert np.array_equal(zero.c, original)
    changed = perturb_prices(lp, .05, 2)
    assert np.array_equal(lp.c, original)
    assert changed.A_eq is lp.A_eq and changed.A_ub is lp.A_ub
    assert changed.b_eq is lp.b_eq and changed.b_ub is lp.b_ub
    nx, ny, T = (lp.meta[k] for k in ('nx', 'ny', 'T'))
    assert np.array_equal(changed.c[nx + ny:], original[nx + ny:])
    ratio = changed.meta['price'] / lp.meta['price']
    assert ((ratio >= .95) & (ratio <= 1.05)).all()
    dc, tt = lp.meta['y_dc'], lp.meta['y_t']
    assert np.allclose(changed.c[nx:nx + ny], original[nx:nx + ny] * ratio[dc, tt])
    delta = (changed.c[:nx] - original[:nx]).reshape(-1, T)
    for i in range(lp.meta['N']):
        edges = np.flatnonzero(lp.meta['pair_i'] == i)
        if len(edges):
            assert np.allclose(delta[edges], delta[edges[0]])


@pytest.mark.parametrize('corruption', ['count', 'duplicate_hour'])
def test_data_audit_rejects_corrupted_aggregates(tmp_path, corruption):
    data = tmp_path / 'data'
    shutil.copytree(ROOT / 'data/processed', data / 'processed')
    shutil.copy(ROOT / 'data/sites.csv', data / 'sites.csv')
    path = data / 'processed/azure_hourly_utc.csv'
    frame = pd.read_csv(path)
    if corruption == 'count':
        frame.loc[0, 'code'] += 1
    else:
        frame.loc[0, 'utc_hour_start_code'] = frame.loc[1, 'utc_hour_start_code']
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='data audit failed'):
        audit(data)
