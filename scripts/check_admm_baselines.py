"""Inspect representative raw HiGHS statuses after the timed ADMM experiments.

Usage: uv run python scripts/check_admm_baselines.py
Writes results/admm_baseline_diagnostics.json. These four diagnostic solves are
separate from the 94 timed main/ablation runs and do not change their CSV rows.
"""
import json
import os
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'
import highspy
from geolb.baselines import _to_highs
from geolb.metrics import kkt_metrics
from geolb.problem import LPData
root = Path(__file__).resolve().parents[1]
rows = []
for name in ['S_seed0', 'M_seed0']:
    lp = LPData.load(root / 'data/instances' / f'{name}.npz')
    for tol in [1e-4, 1e-6]:
        h = highspy.Highs()
        for key, value in dict(output_flag=False, solver='ipm', run_crossover='off',
                               primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol,
                               ipm_optimality_tolerance=tol, threads=1, time_limit=600.).items():
            h.setOptionValue(key, value)
        h.passModel(_to_highs(lp))
        run_status = h.run()
        sol, info = h.getSolution(), h.getInfo()
        row = dict(instance=name, tol=tol, run_status=str(run_status),
                   model_status=h.modelStatusToString(h.getModelStatus()),
                   primal_solution_status=info.primal_solution_status,
                   dual_solution_status=info.dual_solution_status,
                   max_primal_infeasibility=info.max_primal_infeasibility,
                   max_dual_infeasibility=info.max_dual_infeasibility,
                   metrics=kkt_metrics(lp, sol.col_value, sol.row_dual[:lp.m_eq], sol.row_dual[lp.m_eq:]))
        rows.append(row)
        print(json.dumps(row), flush=True)
(root/'results/admm_baseline_diagnostics.json').write_text(json.dumps(rows, indent=2))
