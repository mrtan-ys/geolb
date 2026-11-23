"""Reproduce member D's experiments without changing the shared benchmark runner.

Usage: .venv/bin/python scripts/run_admm_experiments.py configs/admm_main.yaml
Runs are sequential with one numerical-library thread. Each completed run is
flushed to CSV; --resume retains completed runs using the saved config, while
--rerun archives previous outputs before starting again. Histories,
solver counters and solution vectors live beside the summary in an ignored folder.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

# Set before importing numerical libraries, including on machines using Accelerate.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from geolb.metrics import converged, kkt_metrics  # noqa: E402
from geolb.problem import LPData  # noqa: E402
from geolb.solvers import SOLVERS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("instance", "variant", "solver", "tol", "status", "kkt_pass", "obj", "ref_obj",
          "rel_obj_err", "iters", "time_s", "wall_time_s", "primal_res", "dual_res", "gap",
          "factorizations", "rho_updates", "rho_final", "n", "m", "nnz", "options", "artifact")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--rerun", action="store_true",
                      help="Archive existing summary and artifacts before a fresh run")
    args = ap.parse_args()
    config_text = args.config.read_text()
    cfg = yaml.safe_load(config_text)
    out = ROOT / cfg["output"]
    artifacts = out.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.rerun and (out.exists() or artifacts.exists()):
        archive = out.parent / "archive" / f"{out.stem}-{time.time_ns()}"
        archive.mkdir(parents=True)
        if out.exists():
            out.rename(archive / "summary.csv")
        if artifacts.exists():
            artifacts.rename(archive / "artifacts")
        print(f"Archived previous outputs to {archive}", flush=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    config_copy = artifacts / "config.yaml"
    done = set()
    if out.exists():
        if not args.resume:
            raise FileExistsError(f"{out} exists; use --resume, --rerun or a new output path")
        if not config_copy.exists() or config_copy.read_text() != config_text:
            raise ValueError("Cannot resume a run with a different config")
        done = {(r["instance"], r["variant"], float(r["tol"]))
                for r in csv.DictReader(out.open())}
    else:
        if args.resume:
            raise FileNotFoundError(out)
        config_copy.write_text(config_text)
        metadata = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "platform": platform.platform(), "machine": platform.machine(),
                    "python": platform.python_version(),
                    "packages": {k: importlib.metadata.version(k)
                                 for k in ("numpy", "scipy", "highspy", "pandas", "pyyaml")},
                    "threads": {k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS")
                                or k == "VECLIB_MAXIMUM_THREADS"}}
        (artifacts / "environment.json").write_text(json.dumps(metadata, indent=2))
        # A readable source snapshot is more useful than a hash of uncommitted code.
        (artifacts / "admm_source.py").write_text((ROOT / "src/geolb/solvers/admm.py").read_text())
        diff = subprocess.run(["git", "diff", "--", "src/geolb/solvers/admm.py"], cwd=ROOT,
                              capture_output=True, text=True, check=True)
        (artifacts / "admm_source.diff").write_text(diff.stdout)
    if (artifacts / "admm_source.py").read_text() != (ROOT / "src/geolb/solvers/admm.py").read_text():
        raise ValueError("ADMM source changed since this run began; choose a new output path")

    index = pd.read_csv(ROOT / "data/instances/index.csv").set_index("instance")
    with out.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not stream.tell():
            writer.writeheader()
        for tol in cfg["tolerances"]:
            for instance in cfg["instances"]:
                lp = LPData.load(ROOT / "data/instances" / f"{instance}.npz")
                ref = float(index.loc[instance, "ref_obj"])
                for variant in cfg["variants"]:
                    name, solver = variant["name"], variant["solver"]
                    if (instance, name, float(tol)) in done:
                        continue
                    opts = dict(variant.get("options", {}))
                    if solver.startswith("highs-"):
                        opts["threads"] = 1
                    ident = f"{instance}__{name}__{float(tol):.0e}"
                    print(f"START {ident}", flush=True)
                    t0 = time.perf_counter()
                    result = SOLVERS[solver](lp, tol=float(tol),
                                             time_limit=float(cfg["time_limit"]), **opts)
                    wall = time.perf_counter() - t0
                    metrics = kkt_metrics(lp, result.x, result.y_eq, result.y_ub)
                    stem = artifacts / ident
                    if result.history:
                        pd.DataFrame(result.history).to_csv(stem.with_suffix(".csv"), index=False)
                    stem.with_suffix(".json").write_text(json.dumps(result.extra, indent=2))
                    np.savez_compressed(stem.with_suffix(".npz"), x=result.x,
                                        y_eq=result.y_eq, y_ub=result.y_ub)
                    row = dict(instance=instance, variant=name, solver=solver, tol=tol,
                               status=result.status, kkt_pass=converged(metrics, float(tol)),
                               obj=result.obj, ref_obj=ref, rel_obj_err=abs(result.obj-ref)/(1+abs(ref)),
                               iters=result.iters, time_s=result.time, wall_time_s=wall,
                               **{k: metrics[k] for k in ("primal_res", "dual_res", "gap")},
                               **{k: result.extra.get(k, "") for k in
                                  ("factorizations", "rho_updates", "rho_final")},
                               n=lp.n, m=lp.m_eq+lp.m_ub, nnz=lp.nnz,
                               options=json.dumps(opts, sort_keys=True),
                               artifact=str(stem.relative_to(ROOT) if stem.is_relative_to(ROOT) else stem))
                    writer.writerow(row)
                    stream.flush()
                    os.fsync(stream.fileno())
                    print(f"DONE  {ident} {result.status} {result.time:.3f}s "
                          f"KKT={max(metrics[k] for k in ('primal_res','dual_res','gap')):.3e} "
                          f"obj_err={row['rel_obj_err']:.3e}", flush=True)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
