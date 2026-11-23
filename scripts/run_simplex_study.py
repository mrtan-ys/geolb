"""Member A's matched pricing and price-perturbation warm-start experiments.

Run after the main benchmark, not concurrently with another timing job:
  uv run python scripts/run_simplex_study.py configs/simplex_ablation.yaml

Each result is immediately written; all failures/timeouts remain in the CSV.
Warm-start time excludes the original solve, which is recorded as pricing/dantzig.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import yaml

from geolb.baselines import solve_highs
from geolb.metrics import kkt_metrics
from geolb.problem import LPData
from geolb.solvers.simplex import solve

ROOT = Path(__file__).resolve().parents[1]


def perturb_prices(lp, fraction, seed):
    """Perturb DC/hour electricity prices; preserve network and shortage costs."""
    meta = lp.meta
    nx, ny, N, T = (int(meta[k]) for k in ('nx', 'ny', 'N', 'T'))
    factors = np.random.default_rng(seed).uniform(1 - fraction, 1 + fraction, (N, T))
    price = np.asarray(meta['price'])
    dc, hour = np.asarray(meta['y_dc']), np.asarray(meta['y_t'])
    # Batch coefficients equal energy_per_unit * PUE * price. Recover each
    # site's fixed energy coefficient from one batch entry, without regenerating RNG.
    energy = np.empty(N)
    for i in range(N):
        positions = np.flatnonzero(dc == i)
        if not len(positions):
            raise ValueError('price study needs at least one batch entry per site')
        j = positions[0]
        energy[i] = lp.c[nx + j] / price[i, hour[j]]
    delta = energy[:, None] * price * (factors - 1)
    cost = lp.c.copy()
    cost[:nx] += delta[np.repeat(meta['pair_i'], T), np.tile(np.arange(T), len(meta['pair_i']))]
    cost[nx:nx + ny] += delta[dc, hour]
    return replace(lp, c=cost, meta={**meta, 'price': price * factors})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    output = ROOT / cfg['output']
    hist = output.with_suffix('')
    hist.mkdir(parents=True, exist_ok=True)
    rows = []
    options = dict(tol=cfg['tol'], time_limit=cfg['time_limit'], every=50)
    environment = dict(system=platform.system(), release=platform.release(), machine=platform.machine(),
                       python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                       threads={k: os.getenv(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                          'VECLIB_MAXIMUM_THREADS')},
                       config=cfg, source_sha256=hashlib.sha256(
                           (ROOT / 'src/geolb/solvers/simplex.py').read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(environment, indent=2) + '\n')

    def measure(inst, problem, experiment, mode, ref, **kwargs):
        start = time.perf_counter()
        result = solve(problem, **options, **kwargs)
        wall = time.perf_counter() - start
        metrics = kkt_metrics(problem, result.x, result.y_eq, result.y_ub)
        row = dict(instance=inst, experiment=experiment, mode=mode, status=result.status,
                   obj=result.obj, ref_obj=ref, rel_obj_err=abs(result.obj - ref) / (1 + abs(ref)),
                   iters=result.iters, time_s=result.time, wall_time_s=wall,
                   **{k: metrics[k] for k in ('primal_res', 'dual_res', 'gap')},
                   **{k: v for k, v in result.extra.items() if k != 'basis'})
        rows.append(row)
        pd.DataFrame(rows).to_csv(output, index=False)
        pd.DataFrame(result.history).to_csv(hist / f'{inst}__{experiment}__{mode}.csv', index=False)
        print(f'{inst} {experiment} {mode}: {result.status}, {result.iters} pivots, '
              f'{result.time:.3f}s, rel_err={row["rel_obj_err"]:.3g}', flush=True)
        return result

    for seed, inst in enumerate(cfg['instances']):
        lp = LPData.load(ROOT / f'data/instances/{inst}.npz')
        reference = solve_highs(lp, 'simplex', tol=1e-8, threads=1)
        if reference.status != 'optimal':
            raise RuntimeError(f'reference failed: {inst}')
        old = None
        for pricing in cfg['pricing']:
            result = measure(inst, lp, 'pricing', pricing, reference.obj, pricing=pricing)
            if pricing == 'dantzig':
                old = result
        if old is None or old.status != 'optimal':
            raise RuntimeError(f'cannot create trustworthy warm start for {inst}')
        for fraction in cfg['price_perturbations']:
            changed = perturb_prices(lp, fraction, seed)
            ref = solve_highs(changed, 'simplex', tol=1e-8, threads=1)
            if ref.status != 'optimal':
                raise RuntimeError(f'perturbed reference failed: {inst}')
            experiment = f'price_{fraction:.0%}'
            for mode in ('cold', 'warm'):
                kwargs = {} if mode == 'cold' else {'basis': old.extra['basis']}
                measure(inst, changed, experiment, mode, ref.obj, **kwargs)
    print(f'wrote {output}', flush=True)


if __name__ == '__main__':
    main()
