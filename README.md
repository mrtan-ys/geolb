# Geographical Load Balancing for Cloud Data Centers

This repository contains the code, configurations, data summaries and experiment
outputs for a multi-period geographical load-balancing linear program. Four LP
algorithms are implemented and compared with HiGHS:

- revised simplex with sparse LU basis solves;
- Mehrotra predictor-corrector primal-dual interior point;
- restarted primal-dual hybrid gradient (PDLP style);
- OSQP-style ADMM.

The problem routes hourly requests from 49 US regions to 7 data centers under
latency and capacity limits, and schedules deferrable batch work over a week.
All methods solve the same LP

```text
min c'x  subject to  A_eq x = b_eq,  A_ub x <= b_ub,  lb <= x <= ub.
```

## Report

The course report is submitted separately and is not included in this
repository. This repository is the code, configuration and numerical-results
artifact that supports the report.

## Results at a glance

- `uv run pytest`: 116 tests pass.
- All four solvers match HiGHS on the S instances and the real case at `1e-6`.
- PDHG has the best scaling on the L family; see `results/group/scaling.csv`.
- The real case saves about 14% per week versus serving every region from its
  nearest data center; see `results/group/application/summary.json`.

Summary tables intended for checking reported numbers are in
`results/group/tables/`. The main comparison is `results/group/main.csv`, and
the PDHG ablation is `results/group/pdhg_ablation.csv`.

## Repository layout

```text
src/geolb/
  problem.py      LPData and Result
  model.py        geographical load-balancing LP
  generator.py    seeded XS/S/M/L synthetic instances
  real_case.py    real-data case (7 sites, 49 regions, 168 hours)
  metrics.py      shared KKT metrics and Recorder
  baselines.py    HiGHS simplex / IPM / PDLP wrappers
  solvers/        simplex.py, ipm.py, pdhg.py, admm.py

scripts/          data, instance, benchmark, experiment and plotting scripts
configs/          YAML experiment configurations
tests/            framework, solver and data checks
data/             committed processed inputs and instance index
results/          committed summaries and selected convergence histories
```

## Quick start

Requirements: Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

The four solvers share the interface

```python
def solve(lp: LPData, tol=1e-6, max_iter=10**6, time_limit=600.0, **opts) -> Result
```

and stop only through `geolb.metrics.converged`, so their reported residuals and
duality gaps are comparable.

## Data and instances

`data/processed/` and `data/sites.csv` are committed. Raw downloads are not
committed and are only needed to rebuild the processed tables from source.

```bash
# Optional: rebuild processed data from the public raw data (~1.8 GB download)
uv run python scripts/download_data.py
uv run python scripts/prepare_data.py

# Build XS/S/M/real, or add L for the scaling experiment
uv run python scripts/build_instances.py
uv run python scripts/build_instances.py --large
```

`data/instances/index.csv` lists every instance, its size, and the HiGHS
reference objective. Built `.npz` files are generated locally and are not
tracked.

Sources, licences and synthesis rules are documented in `data/README.md`.

## Reproducing experiments

For comparable timing, pin numerical libraries to one thread:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

A quick end-to-end check is the smoke configuration:

```bash
uv run python scripts/run_benchmark.py configs/smoke.yaml
```

The full experiment matrix uses the group runner:

```bash
uv run python scripts/build_instances.py --large
uv run python scripts/run_group_experiments.py configs/group_main.yaml
uv run python scripts/run_group_experiments.py configs/group_pdhg_ablation.yaml
uv run python scripts/run_group_experiments.py configs/group_scaling.yaml
uv run python scripts/run_group_experiments.py configs/group_scaling_l.yaml
uv run python scripts/run_group_experiments.py configs/group_sensitivity.yaml
uv run python scripts/run_group_experiments.py configs/group_stability.yaml
uv run python scripts/run_application.py
```

The group runner resumes from existing summary CSV rows. For fresh timings,
move the existing `results/group/*.csv` summaries out of the way first.

Individual algorithm studies:

```bash
uv run python scripts/run_simplex_study.py configs/simplex_ablation.yaml
uv run python scripts/run_admm_experiments.py configs/admm_main.yaml --rerun
uv run python scripts/run_admm_experiments.py configs/admm_ablation.yaml --rerun
uv run python scripts/analyze_admm_results.py
```

## Summary figures and tables

```bash
uv run python scripts/make_group_figures.py
```

This reads the committed summaries and selected convergence histories and
writes `results/group/tables/` and `results/group/figures/`. The latter is
generated locally and is not tracked.

## GPU (optional)

CPU is the default. GPU PDHG uses CuPy and requires an NVIDIA GPU with a CUDA
12.x runtime:

```bash
uv sync --extra gpu
uv run --extra gpu python -c "import cupy; print(cupy.__version__)"
```

GPU results are hardware-dependent and are not part of the main CPU timing
tables.

## Licence and data

Code is released under the MIT licence; see `LICENSE`. The processed demand
data are derived from the Azure LLM Inference Trace 2024 (CC-BY), and the region
data are from the US Census Bureau (public domain). See `data/README.md` for
attribution and the modelling assumptions used for synthetic prices and
capacities.

## Limitations

- Electricity prices, capacities and batch workloads are synthetic modelling
  assumptions, not measurements.
- Final timing tables were produced on one machine with one thread per solver;
  timings from other machines are not directly comparable.
- GPU acceleration is optional and depends on the available hardware.
