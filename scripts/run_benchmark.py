"""Run solvers on instances according to a YAML config and write one CSV row per run.

Usage:
    uv run python scripts/run_benchmark.py configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from geolb.metrics import kkt_metrics
from geolb.problem import LPData
from geolb.solvers import SOLVERS

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    index = pd.read_csv(INSTANCES / "index.csv").set_index("instance")
    out = ROOT / cfg["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_dir = out.with_suffix("")  # per-run convergence histories
    hist_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for inst in cfg["instances"]:
        path = INSTANCES / f"{inst}.npz"
        if not path.exists():
            print(f"skip {inst}: {path.name} not built (run scripts/build_instances.py)")
            continue
        lp = LPData.load(path)
        ref = index.loc[inst].get("ref_obj", float("nan"))
        for solver in cfg["solvers"]:
            opts = cfg.get("options", {}).get(solver, {})
            try:
                res = SOLVERS[solver](lp, tol=cfg["tol"], time_limit=cfg["time_limit"], **opts)
            except NotImplementedError:
                print(f"skip {solver}: not implemented")
                continue
            k = kkt_metrics(lp, res.x, res.y_eq, res.y_ub)
            row = {"instance": inst, "solver": solver, "status": res.status, "obj": res.obj,
                   "rel_obj_err": abs(res.obj - ref) / (1 + abs(ref)), "iters": res.iters,
                   "time_s": res.time, **{key: k[key] for key in ("primal_res", "dual_res", "gap")},
                   "options": json.dumps(opts)}
            rows.append(row)
            if res.history:
                pd.DataFrame(res.history).to_csv(hist_dir / f"{inst}__{solver}.csv", index=False)
            print({key: (f"{v:.3e}" if isinstance(v, float) else v) for key, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
