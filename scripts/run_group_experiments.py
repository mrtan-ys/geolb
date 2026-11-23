"""Group-level experiment driver: several solvers, tolerances and generated instances per config.

Differences from run_benchmark.py: rows are appended as soon as each run finishes (an interrupted
config resumes where it stopped), every row records the wall time of the whole solver call and
whether the shared KKT test passes, and instances can be generated on the fly (sensitivity,
stability, scaling and ill-conditioned variants).

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        uv run python scripts/run_group_experiments.py configs/group_main.yaml

Instance specs in the YAML `instances` list:
    S_seed0                                          file in data/instances/
    {name: SM_seed0, size: SM, seed: 0}              generated; size from SIZES or EXTRA_SIZES
    {name: S_cap1.05_s0, size: S, seed: 0, kwargs: {cap_ratio: 1.05}}
    {name: real_nearest, real: {dmax_ms: 0}}         real case with keyword overrides
    {name: S_ill_s0, size: S, seed: 0, ill: 3}       objective scaled column-wise by 10^U(-3, 3)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geolb.baselines import solve_highs
from geolb.generator import SIZES, synthetic_instance
from geolb.metrics import converged, kkt_metrics
from geolb.problem import LPData
from geolb.real_case import real_case_instance
from geolb.solvers import SOLVERS

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"
REF_CACHE = ROOT / "results" / "group" / "reference_objectives.csv"

# Intermediate sizes for the scaling study (dmax = 25 ms gives roughly 6e4 and 1.3e6 variables).
EXTRA_SIZES = {
    "SM": dict(N=20, J=150, T=36, B=20),
    "ML": dict(N=40, J=600, T=96, B=100),
}


def build(spec) -> tuple[str, LPData, float]:
    """Return (name, lp, reference objective)."""
    if isinstance(spec, str):
        lp = LPData.load(INSTANCES / f"{spec}.npz")
        index = pd.read_csv(INSTANCES / "index.csv").set_index("instance")
        ref = float(index.loc[spec, "ref_obj"]) if spec in index.index else reference(spec, lp)
        return spec, lp, ref
    name = spec["name"]
    if "real" in spec:
        lp = real_case_instance(**(spec["real"] or {}))
    else:
        size = spec["size"]
        dims = SIZES.get(size) or EXTRA_SIZES[size]
        lp = synthetic_instance(**dims, seed=int(spec.get("seed", 0)), **spec.get("kwargs", {}))
    if spec.get("ill"):
        rng = np.random.default_rng(10_000 + int(spec.get("seed", 0)))
        e = float(spec["ill"])
        lp.c = lp.c * 10.0 ** rng.uniform(-e, e, lp.c.size)
    return name, lp, reference(name, lp)


def reference(name: str, lp: LPData) -> float:
    cache = pd.read_csv(REF_CACHE).set_index("instance") if REF_CACHE.exists() else None
    if cache is not None and name in cache.index:
        return float(cache.loc[name, "ref_obj"])
    res = solve_highs(lp, "simplex", tol=1e-9, time_limit=3600.0, threads=1)
    ref = res.obj if res.status == "optimal" else float("nan")
    row = pd.DataFrame([{"instance": name, "ref_obj": ref, "status": res.status, "n": lp.n}])
    REF_CACHE.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(REF_CACHE, mode="a", header=not REF_CACHE.exists(), index=False)
    return ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    out = ROOT / cfg["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_dir = out.with_suffix("")
    hist_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev.instance, prev.label, prev.tol.round(12)))
    time_limit = float(cfg.get("time_limit", 600))
    default_tols = cfg.get("tols", [1e-6])

    for spec in cfg["instances"]:
        name = spec if isinstance(spec, str) else spec["name"]
        todo = [(r, float(t)) for r in cfg["runs"] for t in r.get("tols", default_tols)
                if (name, r["label"], round(float(t), 12)) not in done
                and name not in r.get("skip", [])
                and (not r.get("only") or name in r["only"])]
        if not todo:
            continue
        name, lp, ref = build(spec)
        for run, tol in todo:
            opts = dict(run.get("options", {}))
            t0 = time.perf_counter()
            try:
                res = SOLVERS[run["solver"]](lp, tol=tol, time_limit=run.get("time_limit", time_limit),
                                             **opts)
            except MemoryError as exc:  # keep going; record the failure
                print(f"{name} {run['label']} {tol:g}: {exc!r}", flush=True)
                continue
            wall = time.perf_counter() - t0
            k = kkt_metrics(lp, res.x, res.y_eq, res.y_ub)
            extra = {key: v for key, v in (res.extra or {}).items()
                     if isinstance(v, (int, float, str, bool)) and not isinstance(v, np.ndarray)}
            row = {
                "instance": name, "label": run["label"], "solver": run["solver"], "tol": tol,
                "status": res.status, "kkt_pass": bool(converged(k, tol)),
                "obj": res.obj, "ref_obj": ref, "rel_obj_err": abs(res.obj - ref) / (1 + abs(ref)),
                "iters": res.iters, "time_s": res.time, "wall_time_s": wall,
                "primal_res": k["primal_res"], "dual_res": k["dual_res"], "gap": k["gap"],
                "n": lp.n, "m": lp.m_eq + lp.m_ub, "nnz": lp.A_eq.nnz + lp.A_ub.nnz,
                "options": json.dumps(opts), "extra": json.dumps(extra, default=str),
            }
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if res.history:
                pd.DataFrame(res.history).to_csv(
                    hist_dir / f"{name}__{run['label']}__{tol:.0e}.csv", index=False)
            print(f"{name:>16} {run['label']:>18} tol={tol:.0e} {res.status:>10} "
                  f"kkt={row['kkt_pass']!s:5} it={res.iters:>7} wall={wall:8.2f}s "
                  f"err={row['rel_obj_err']:.1e}", flush=True)
    print(f"done {out}")


if __name__ == "__main__":
    main()
