"""Build the benchmark instance set into data/instances/ and record reference optima.

Usage:
    uv run python scripts/build_instances.py            # real case + XS/S/M with 5 seeds
    uv run python scripts/build_instances.py --large    # also L (seed 0), about 5e6 variables
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from geolb.baselines import reference_objective
from geolb.generator import sized_instance
from geolb.real_case import real_case_instance

OUT = Path(__file__).resolve().parents[1] / "data" / "instances"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--large", action="store_true", help="also build L (seed 0)")
    ap.add_argument("--no-reference", action="store_true", help="skip HiGHS reference optima")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = []
    if (OUT.parent / "processed" / "regions.csv").exists():
        jobs.append(("real", lambda: real_case_instance(seed=0)))
    else:
        print("skip real case: data/processed/regions.csv missing (run download/prepare scripts)")
    for size in ("XS", "S", "M"):
        for seed in range(args.seeds):
            jobs.append((f"{size}_seed{seed}", lambda size=size, seed=seed: sized_instance(size, seed)))
    if args.large:
        jobs.append(("L_seed0", lambda: sized_instance("L", 0)))

    rows = []
    for name, make in jobs:
        lp = make()
        lp.save(OUT / f"{name}.npz")
        row = {"instance": name, "family": lp.meta["family"], **lp.summary(),
               "N": lp.meta["N"], "J": lp.meta["J"], "T": lp.meta["T"], "B": lp.meta["B"]}
        if not args.no_reference and not name.startswith("L"):
            t0 = time.perf_counter()
            row["ref_obj"] = reference_objective(lp)
            row["ref_time_s"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "index.csv", index=False)
    print(f"wrote {len(rows)} instances to {OUT}")


if __name__ == "__main__":
    main()
