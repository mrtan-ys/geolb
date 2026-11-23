"""Summarize member D's saved results and regenerate publication-size PNG/SVG plots.

Usage: .venv/bin/python scripts/analyze_admm_results.py
Failed/time-limited runs remain in tables; timing medians describe successful runs
only, with success counts alongside them. No theoretical rate is fitted to a
single noisy convergence trajectory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

# Keep font caches writable when the user's home directory is read-only.
cache = Path(__file__).resolve().parents[1] / "results/admm_figures/.cache"
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geolb.metrics import kkt_metrics  # noqa: E402
from geolb.problem import LPData  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/admm_figures"
METRICS = ["primal_res", "dual_res", "gap"]


def load_results():
    tables = []
    for experiment in ("main", "ablation"):
        path = ROOT / f"results/admm_{experiment}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["experiment"] = experiment
        frame["size"] = frame["instance"].str.split("_").str[0]
        frame["max_kkt"] = frame[METRICS].max(axis=1)
        frame["success"] = ((frame.status == "optimal") & (frame.max_kkt <= frame.tol)
                            & np.isfinite(frame[METRICS]).all(axis=1))
        tables.append(frame)
    return pd.concat(tables, ignore_index=True)


def validate(frame):
    """Recompute summary metrics from stored primal/dual vectors on original LPs."""
    for instance, group in frame.groupby("instance"):
        lp = LPData.load(ROOT / "data/instances" / f"{instance}.npz")
        for _, row in group.iterrows():
            with np.load((ROOT / row.artifact).with_suffix(".npz")) as values:
                m = kkt_metrics(lp, values["x"], values["y_eq"], values["y_ub"])
                np.testing.assert_allclose(lp.c @ values["x"], row.obj, rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose([m[k] for k in METRICS], row[METRICS].astype(float),
                                           rtol=1e-10, atol=1e-13)
            if row.solver == "admm":
                h = pd.read_csv((ROOT / row.artifact).with_suffix(".csv"))
                assert h.iloc[-1]["iter"] == row.iters
                np.testing.assert_allclose(h.iloc[-1][METRICS], row[METRICS].astype(float),
                                           rtol=1e-10, atol=1e-13)
                extra = json.loads((ROOT / row.artifact).with_suffix(".json").read_text())
                assert extra["factorizations"] == extra["rho_updates"] + 1
                if not json.loads(row.options).get("rho_adapt", True):
                    assert extra["factorizations"] == 1


def summary(frame):
    rows = []
    for keys, group in frame.groupby(["experiment", "size", "tol", "variant"], sort=False):
        good = group[group.success]
        quantiles = good.time_s.quantile([0.25, 0.5, 0.75])
        wall = good.wall_time_s.quantile([0.25, 0.5, 0.75])
        rows.append(dict(zip(["experiment", "size", "tol", "variant"], keys)) |
                    {"runs": len(group), "successes": len(good),
                     "kkt_passes": int(((group.max_kkt <= group.tol) &
                                        np.isfinite(group[METRICS]).all(axis=1)).sum()),
                     "time_q25_s": quantiles.loc[0.25], "time_median_s": quantiles.loc[0.5],
                     "time_q75_s": quantiles.loc[0.75], "time_iqr_s": quantiles.loc[0.75]-quantiles.loc[0.25],
                     "wall_q25_s": wall.loc[0.25], "wall_median_s": wall.loc[0.5],
                     "wall_q75_s": wall.loc[0.75], "wall_iqr_s": wall.loc[0.75]-wall.loc[0.25],
                     "iters_median": good.iters.median(), "worst_kkt": group.max_kkt.max(),
                     "worst_obj_err": group.rel_obj_err.max()})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/admm_summary.csv", index=False)
    print(table.to_string(index=False))
    return table


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


def convergence(frame):
    for instance in ("S_seed0", "M_seed0", "real"):
        data = frame[(frame.instance == instance) & (frame.solver == "admm") &
                     (frame.tol == 1e-4)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for _, row in data.iterrows():
            history = pd.read_csv((ROOT / row.artifact).with_suffix(".csv"))
            error = history[METRICS].max(axis=1).clip(lower=1e-16)
            axes[0].semilogy(history.time, error, label=row.variant)
            axes[1].loglog(history["iter"].clip(lower=1), error, label=row.variant)
        for ax in axes:
            ax.axhline(1e-4, color="0.4", linestyle=":", linewidth=1)
            ax.set_ylabel("Max relative KKT error")
            ax.grid(alpha=0.2)
        axes[0].set_xlabel("Solver time (s)")
        axes[1].set_xlabel("Iteration")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"ADMM convergence: {instance}, tolerance 1e-4")
        save(fig, f"convergence_{instance}")


def accuracy(frame):
    for instance in ("M_seed0", "real"):
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        for _, row in frame[(frame.instance == instance) & (frame.variant == "adaptive")].iterrows():
            h = pd.read_csv((ROOT / row.artifact).with_suffix(".csv"))
            error = h[METRICS].max(axis=1).clip(lower=1e-16)
            line, = ax.semilogy(h.time, error, linestyle="--" if row.tol == 1e-6 else "-",
                               label=f"tol={row.tol:.0e}, {row.status}")
            ax.plot(h.time.iloc[-1], error.iloc[-1], "o", color=line.get_color(), markersize=4)
        ax.set(xlabel="Solver time (s)", ylabel="Max relative KKT error",
               title=f"Adaptive ADMM: {instance}")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        save(fig, f"accuracy_{instance}")


def timings(frame):
    main = frame[(frame.experiment == "main") & frame.success]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    variants = ["adaptive", "highs-simplex", "highs-ipm"]
    colors = ["#0072b2", "#d55e00", "#009e73"]
    for ax, tol in zip(axes, [1e-4, 1e-6]):
        for j, variant in enumerate(variants):
            for i, size in enumerate(["S", "M", "real"]):
                values = main[(main.variant == variant) & (main.tol == tol) &
                              (main["size"] == size)].wall_time_s
                if len(values):
                    q = values.quantile([.25, .5, .75]).values
                    ax.errorbar(i + (j-1)*.2, q[1], yerr=[[q[1]-q[0]], [q[2]-q[1]]],
                                fmt="o", capsize=3, color=colors[j],
                                label=variant if i == 0 else None)
                    attempts = len(frame[(frame.experiment == "main") & (frame.variant == variant) &
                                         (frame.tol == tol) & (frame["size"] == size)])
                    ax.annotate(f"{len(values)}/{attempts}", (i + (j-1)*.2, q[2]),
                                xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
        ax.set(yscale="log", xticks=range(3), xticklabels=["S (5 seeds)", "M (5 seeds)", "real (1 case)"],
               title=f"Tolerance {tol:.0e}", xlabel="Instance family")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Full call wall time (s), median and IQR")
    lower, upper = axes[0].get_ylim()
    axes[0].set_ylim(lower, upper * 1.6)  # leave room for the success-count labels
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Successful runs: median and IQR; labels show success / attempts", fontsize=10)
    save(fig, "timing")


def real_allocation(frame):
    selected = frame[(frame.instance == "real") & (frame.variant == "adaptive") &
                     (frame.tol == 1e-6)]
    if selected.empty:
        return
    row = selected.iloc[0]
    lp = LPData.load(ROOT / "data/instances/real.npz")
    with np.load((ROOT / row.artifact).with_suffix(".npz")) as values:
        x, y_ub = values["x"], values["y_ub"]
    meta = lp.meta
    N, T, nx, ny = (meta[k] for k in ("N", "T", "nx", "ny"))
    online, batch = np.zeros((N, T)), np.zeros((N, T))
    np.add.at(online, meta["pair_i"], x[:nx].reshape(-1, T))
    np.add.at(batch, (meta["y_dc"], meta["y_t"]), x[nx:nx+ny])
    capacity = meta["capacity"]
    load = online + batch
    sites = meta["sites"].split(",")
    # Keep signed numerical values in the exported table for reproducibility.
    pd.DataFrame({"site": np.repeat(sites, T), "utc_hour": np.tile(np.arange(T), N),
                  "online": online.ravel(), "batch": batch.ravel(),
                  "capacity": capacity.ravel(), "utilization": (load/capacity).ravel(),
                  "price": meta["price"].ravel(), "capacity_value": -y_ub}).to_csv(
                      ROOT / "results/admm_real_allocation.csv", index=False)
    details = {"status": row.status, "requested_tol": float(row.tol), "obj": float(row.obj),
               "reference_obj": float(row.ref_obj), "rel_obj_err": float(row.rel_obj_err),
               "min_x": float(x.min()), "max_eq_violation": float(abs(lp.A_eq@x-lp.b_eq).max()),
               "max_capacity_violation": float(np.maximum(lp.A_ub@x-lp.b_ub, 0).max()),
               "online_cost": float(lp.c[:nx]@x[:nx]),
               "batch_cost": float(lp.c[nx:nx+ny]@x[nx:nx+ny]),
               "unserved_penalty": float(lp.c[nx+ny:]@x[nx+ny:]),
               "unserved_signed_total": float(x[nx+ny:].sum()),
               "unserved_positive_total": float(np.maximum(x[nx+ny:], 0).sum()),
               "online_demand_total": float(meta["demand"].sum()),
               "sites": [{"site": name, "online": float(online[i].sum()),
                          "batch": float(batch[i].sum()),
                          "mean_utilization": float(np.mean(load[i]/capacity[i]))}
                         for i, name in enumerate(sites)]}
    (ROOT / "results/admm_real_details.json").write_text(json.dumps(details, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    image = axes[0].imshow(load/capacity, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    axes[0].set(yticks=range(N), yticklabels=sites, title=f"Real-case capacity utilization ({row.status})")
    fig.colorbar(image, ax=axes[0], label="Allocated / capacity", pad=.01)
    image = axes[1].imshow(-y_ub.reshape(N, T), aspect="auto", cmap="magma")
    axes[1].set(yticks=range(N), yticklabels=sites, xlabel="UTC hour", title="Marginal value of capacity")
    fig.colorbar(image, ax=axes[1], label="Cost reduction / load unit", pad=.01)
    save(fig, "real_allocation")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    frame = load_results()
    validate(frame)
    summary(frame)
    convergence(frame)
    accuracy(frame)
    timings(frame)
    real_allocation(frame)
    print(f"Verified saved solution vectors for {len(frame)} runs. Figures: {FIG}")


if __name__ == "__main__":
    main()
