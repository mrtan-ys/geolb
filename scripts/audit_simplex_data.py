"""Audit member A's data responsibilities without downloading the large Azure traces.

Rebuild the local-week profile from committed UTC hourly counts; verify input
invariants and the generated real LP. If the original Census file is present,
compare its population and coordinates with processed/regions.csv as well.
Outputs: results/simplex_data_audit.json (small, no raw requests or identities).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geolb.baselines import solve_highs
from geolb.metrics import kkt_metrics
from geolb.model import rtt_ms
from geolb.real_case import load_inputs, regional_demand, real_case_instance

ROOT = Path(__file__).resolve().parents[1]


def audit(data_dir: Path = ROOT / 'data') -> dict:
    sites, regions, profile = load_inputs(data_dir)
    hourly = pd.read_csv(data_dir / 'processed/azure_hourly_utc.csv')
    checks = []

    def check(name, condition):
        if not bool(condition):
            raise ValueError(f'data audit failed: {name}')
        checks.append(name)

    check('168 unique local weekly hours', len(profile) == 168 and
          np.array_equal(profile.local_hour_of_week, np.arange(168)))
    check('168 hourly count rows', len(hourly) == 168)
    check('nonnegative integral counts', all(
        np.isfinite(hourly[k]).all() and (hourly[k] >= 0).all() and
        np.equal(hourly[k], np.floor(hourly[k])).all() for k in ('code', 'conv')))
    rebuilt = {}
    for trace in ('code', 'conv'):
        dates = pd.to_datetime(hourly[f'utc_hour_start_{trace}'], utc=True)
        check(f'{trace}: continuous UTC week', dates.is_unique and
              (dates.diff().dropna() == pd.Timedelta(hours=1)).all())
        local = dates + pd.Timedelta(hours=-5)
        idx = local.dt.day_of_week.to_numpy() * 24 + local.dt.hour.to_numpy()
        check(f'{trace}: weekly indices are a permutation', len(np.unique(idx)) == 168)
        values = np.zeros(168, dtype=np.int64)
        values[idx] = hourly[trace].to_numpy()
        rebuilt[trace] = values
    check('code profile exactly reconstructed', np.array_equal(rebuilt['code'], profile.code_requests))
    check('conversation profile exactly reconstructed', np.array_equal(rebuilt['conv'], profile.conv_requests))
    total = rebuilt['code'] + rebuilt['conv']
    check('total request conservation', np.array_equal(total, profile.total_requests))
    check('profile normalization', np.allclose(profile.share, total / total.mean(), atol=1e-14, rtol=1e-14))
    check('49 unique continental states and DC', len(regions) == 49 and regions.state.is_unique and
          'DC' in set(regions.state) and not set(regions.state) & {'AK', 'HI', 'PR'})
    check('population positive', (regions.population > 0).all())
    check('geographic coordinates in bounds', regions.lat.between(-90, 90).all() and
          regions.lon.between(-180, 180).all() and sites.lat.between(-90, 90).all() and
          sites.lon.between(-180, 180).all())
    check('May timezone assumptions valid', regions.utc_offset_may.isin([-7, -6, -5, -4]).all() and
          regions.loc[regions.state == 'AZ', 'utc_offset_may'].iloc[0] == -7)
    check('seven distinct sites with valid modelling parameters', len(sites) == 7 and
          sites.site_id.is_unique and (sites.pue >= 1).all() and
          (sites.capacity_weight > 0).all() and (sites.base_price_usd_mwh > 0).all())
    census_path = data_dir / 'raw/census_cenpop2020/CenPop2020_Mean_ST.txt'
    census_verified = False
    if census_path.exists():
        census = pd.read_csv(census_path, encoding='utf-8-sig')
        census.columns = census.columns.str.strip().str.upper()
        joined = regions.merge(census, left_on='name', right_on='STNAME', validate='one_to_one')
        check('49 Census source matches', len(joined) == 49)
        check('Census population exact match', np.array_equal(joined.population, joined.POPULATION))
        check('Census coordinates match', np.allclose(joined.lat, joined.LATITUDE, rtol=0, atol=1e-6) and
              np.allclose(joined.lon, joined.LONGITUDE, rtol=0, atol=1e-6))
        census_verified = True
    demand = regional_demand(regions, profile, 168, 1000)
    expected = 168000 * regions.population.to_numpy() / regions.population.sum()
    check('regional weekly demand preserves population shares', np.allclose(demand.sum(axis=1), expected))
    lp = real_case_instance(data_dir=data_dir)
    other = real_case_instance(data_dir=data_dir)
    check('fixed-seed real instance reproducible', np.array_equal(lp.c, other.c) and
          np.array_equal(lp.b_eq, other.b_eq) and np.array_equal(lp.b_ub, other.b_ub) and
          (lp.A_eq != other.A_eq).nnz == 0 and (lp.A_ub != other.A_ub).nnz == 0)
    interactive = float(lp.b_eq[:49 * 168].sum())
    batch = float(lp.b_eq[49 * 168:].sum())
    check('batch is 30 percent of combined load', np.isclose(batch / (interactive + batch), .3))
    distances = rtt_ms(sites.lat.to_numpy(), sites.lon.to_numpy(),
                       regions.lat.to_numpy(), regions.lon.to_numpy())
    admitted = distances[lp.meta['pair_i'], lp.meta['pair_j']]
    forced = np.flatnonzero(admitted > lp.meta['dmax_ms'])
    reference = solve_highs(lp, 'simplex', tol=1e-8)
    metrics = kkt_metrics(lp, reference.x, reference.y_eq, reference.y_ub)
    check('real instance feasible and solved by reference', reference.status == 'optimal' and
          max(metrics[k] for k in ('primal_res', 'dual_res', 'gap')) <= 1e-6)
    filenames = ['sites.csv', 'processed/regions.csv', 'processed/demand_profile.csv',
                 'processed/azure_hourly_utc.csv']
    return dict(status='passed', checks=checks, sha256={p: hashlib.sha256((data_dir / p).read_bytes()).hexdigest()
                                                       for p in filenames},
                population_total=int(regions.population.sum()),
                code_requests=int(total.sum() - rebuilt['conv'].sum()),
                conversation_requests=int(rebuilt['conv'].sum()),
                mean_profile=float(profile.share.mean()), real_lp=lp.summary(),
                interactive_load=interactive, batch_load=batch,
                batch_fraction_total=batch / (batch + interactive),
                forced_nearest_pairs=[dict(site=str(sites.iloc[lp.meta['pair_i'][e]].site_id),
                                           region=str(regions.iloc[lp.meta['pair_j'][e]].state),
                                           latency_ms=float(admitted[e])) for e in forced],
                reference_objective=reference.obj, reference_kkt=metrics,
                census_source_verified=census_verified,
                azure_raw_requests_reaggregated=False,
                audit_boundary='UTC hourly aggregates verified; full raw Azure request traces not downloaded/reaggregated.')


if __name__ == '__main__':
    result = audit()
    output = ROOT / 'results/simplex_data_audit.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
