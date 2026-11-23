"""E9 application results on the real-data case, from exact (vertex) HiGHS simplex solutions.

Outputs in results/group/application/:
  summary.json          cost breakdown for the optimal plan and the nearest-site baseline,
                        plus a latency-limit sweep
  site_hour.csv         per site and hour: online load, batch load, capacity, price, capacity dual
  region_hour_dual.csv  per region and hour: marginal cost of one more unit of demand

Usage:
    uv run python scripts/run_application.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from geolb.baselines import solve_highs
from geolb.metrics import kkt_metrics
from geolb.model import rtt_ms
from geolb.real_case import load_inputs, real_case_instance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "group" / "application"
NET_COST_PER_MS = 0.02  # build_glb_lp default


def breakdown(lp, x) -> dict:
    m = lp.meta
    nx, ny = m["nx"], m["ny"]
    pi, pj = m["pair_i"], m["pair_j"]
    xe = np.arange(nx) // m["T"]
    c = lp.c
    sites, regions, _ = load_inputs()
    rtt = rtt_ms(sites["lat"].to_numpy(float), sites["lon"].to_numpy(float),
                 regions["lat"].to_numpy(float), regions["lon"].to_numpy(float))
    network_x = NET_COST_PER_MS * rtt[pi, pj][xe]
    energy_x = c[:nx] - network_x
    xs, ys, ss = x[:nx], x[nx:nx + ny], x[nx + ny:]
    return {
        "total": float(c @ x),
        "energy_online": float(energy_x @ xs),
        "energy_batch": float(c[nx:nx + ny] @ ys),
        "network": float(network_x @ xs),
        "unserved_penalty": float(c[nx + ny:] @ ss),
        "unserved_units": float(ss.sum()),
        "mean_rtt_ms": float((network_x / NET_COST_PER_MS) @ xs / max(xs.sum(), 1e-12)),
        "online_units": float(xs.sum()),
    }


def solve(lp):
    res = solve_highs(lp, "simplex", tol=1e-9, threads=1)
    k = kkt_metrics(lp, res.x, res.y_eq, res.y_ub)
    assert res.y_eq is not None and res.y_ub is not None
    assert res.status == "optimal" and max(k["primal_res"], k["dual_res"], k["gap"]) < 1e-8
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lp = real_case_instance()
    res = solve(lp)
    m = lp.meta
    N, J, T, nx, ny = m["N"], m["J"], m["T"], m["nx"], m["ny"]
    sites, regions = m["sites"].split(","), m["regions"].split(",")

    # per site and hour
    xe, xt = np.divmod(np.arange(nx), T)
    online = np.zeros((N, T)); np.add.at(online, (m["pair_i"][xe], xt), res.x[:nx])
    batch = np.zeros((N, T)); np.add.at(batch, (m["y_dc"], m["y_t"]), res.x[nx:nx + ny])
    mu = res.y_ub.reshape(N, T)  # <= 0: saving per extra unit of capacity is -mu
    rows = []
    for i in range(N):
        for t in range(T):
            rows.append({"site": sites[i], "hour": t, "online": online[i, t], "batch": batch[i, t],
                         "capacity": m["capacity"][i, t], "price": m["price"][i, t],
                         "capacity_value": -mu[i, t]})
    pd.DataFrame(rows).to_csv(OUT / "site_hour.csv", index=False)
    lam = res.y_eq[:J * T].reshape(J, T)
    pd.DataFrame(lam, index=regions).rename_axis("region").to_csv(OUT / "region_hour_dual.csv")

    # nearest-site baseline (every region served only by its nearest data center) and a latency sweep
    sweep = []
    for dmax in [0, 15, 20, 25, 30, 40, 50, 60, 1e9]:
        lpd = real_case_instance(dmax_ms=dmax)
        r = solve(lpd)
        b = breakdown(lpd, r.x)
        sweep.append({"dmax_ms": None if dmax >= 1e9 else dmax, "pairs": int(lpd.meta["E"]),
                      "n": lpd.n, **b})
    base = breakdown(lp, res.x)
    nearest = sweep[0]
    util = (online + batch) / m["capacity"]
    summary = {
        "optimal": base,
        "nearest_site": nearest,
        "saving_vs_nearest": {"absolute": nearest["total"] - base["total"],
                              "relative": (nearest["total"] - base["total"]) / nearest["total"]},
        "site_mean_utilization": dict(zip(sites, util.mean(axis=1).round(4).tolist())),
        "site_hours_at_capacity": dict(zip(sites, (util > 1 - 1e-6).sum(axis=1).tolist())),
        "binding_capacity_share": float((mu < -1e-9).mean()),
        "latency_sweep": sweep,
    }
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "latency_sweep"}, indent=2))
    for s in sweep:
        print(s["dmax_ms"], s["pairs"], round(s["total"], 1), round(s["unserved_units"], 2))


if __name__ == "__main__":
    main()
