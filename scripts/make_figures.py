"""Figures for the report and slides, generated only from files in data/ and results/.

Usage:
    uv run python scripts/make_figures.py                       # data overview
    uv run python scripts/make_figures.py results/smoke.csv     # plus convergence curves of that run
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"


def demand_profile() -> None:
    p = pd.read_csv(ROOT / "data" / "processed" / "demand_profile.csv")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(p["local_hour_of_week"], p["code_requests"] / 1e3, label="code completion")
    ax.plot(p["local_hour_of_week"], p["conv_requests"] / 1e3, label="conversation")
    ax.set_xticks(range(0, 169, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    ax.set_ylabel("requests per hour (k)")
    ax.set_title("Azure LLM inference trace 2024, by local hour of week (US Central)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "demand_profile.pdf")


def convergence(run_csv: Path) -> None:
    hist_dir = run_csv.with_suffix("")
    for inst in sorted({f.name.split("__")[0] for f in hist_dir.glob("*__*.csv")}):
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for f in sorted(hist_dir.glob(f"{inst}__*.csv")):
            h = pd.read_csv(f)
            kkt = h[["primal_res", "dual_res", "gap"]].max(axis=1)
            ax.semilogy(h["time"], kkt, label=f.stem.split("__")[1])
        ax.set_xlabel("wall-clock time (s)")
        ax.set_ylabel("max relative KKT error")
        ax.set_title(inst)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"convergence_{inst}.pdf")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    demand_profile()
    for arg in sys.argv[1:]:
        convergence(ROOT / arg)
    print(f"figures in {FIG}")
