"""Summary tables and report figures for the group experiments (E1-E6, E9).

Reads results/group/*.csv, results/admm_main.csv (ADMM main runs, same machine) and
results/group/application/; writes results/group/tables/*.csv and results/group/figures/*.{pdf,png}.

Usage:
    uv run python scripts/make_group_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "group"
FIG, TAB = G / "figures", G / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
    "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False,
})
# Fixed identity per algorithm (validated categorical order); HiGHS references stay neutral.
COLOR = {"simplex": "#2a78d6", "ipm": "#eb6834", "pdhg": "#1baf7a", "admm": "#eda100",
         "highs-simplex": "#52514e", "highs-ipm": "#8a8984", "highs-pdlp": "#b5b4ae"}
NAME = {"simplex": "Revised simplex (A)", "ipm": "Mehrotra IPM (B)", "pdhg": "Restarted PDHG (C)",
        "admm": "ADMM (D)", "highs-simplex": "HiGHS dual simplex", "highs-ipm": "HiGHS IPM",
        "highs-pdlp": "HiGHS PDLP"}
ORDER = ["simplex", "ipm", "pdhg", "admm", "highs-simplex", "highs-ipm", "highs-pdlp"]
OURS = ORDER[:4]
TEXT2 = "#52514e"


def save(fig, name):
    fig.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{fmt}", bbox_inches="tight")
    plt.close(fig)


def family(inst: str) -> str:
    return "real" if inst.startswith("real") else inst.split("_")[0]


def first_hit(hist: Path, tol: float):
    """(time, iter) at which the recorded max KKT first reaches tol, else None."""
    h = pd.read_csv(hist)
    k = h[["primal_res", "dual_res", "gap"]].max(axis=1)
    hit = h[k <= tol]
    return None if hit.empty else (float(hit.time.iloc[0]), int(hit["iter"].iloc[0]))


# ---------------------------------------------------------------- E1 main comparison
def load_main() -> pd.DataFrame:
    d = pd.read_csv(G / "main.csv")
    d["hpath"] = [G / "main" / f"{i}__{lab}__{t:.0e}.csv" for i, lab, t in zip(d.instance, d.label, d.tol)]
    # simplex on M: one 1e-6 run per seed; 1e-4 is read off the same trajectory
    sm = pd.read_csv(G / "simplex_m.csv") if (G / "simplex_m.csv").exists() else d.iloc[:0].copy()
    sm["hpath"] = [G / "simplex_m" / f"{i}__simplex__1e-06.csv" for i in sm.instance]
    rows = [sm]
    for _, r in sm.iterrows():
        hit = first_hit(r.hpath, 1e-4)
        r4 = r.copy()
        r4["tol"] = 1e-4
        if hit is not None:
            r4["kkt_pass"], r4["status"], r4["time_s"], r4["iters"] = True, "optimal", hit[0], hit[1]
            r4["wall_time_s"] = hit[0]
        else:
            r4["kkt_pass"] = False
        rows.append(r4.to_frame().T)
    a = pd.read_csv(ROOT / "results" / "admm_main.csv")
    a = a[a.variant == "adaptive"].copy()
    a["label"] = "admm"
    a["hpath"] = [ROOT / "results" / "admm_main" / f"{i}__adaptive__{t:.0e}.csv"
                 for i, t in zip(a.instance, a.tol)]
    d = pd.concat([d] + rows + [a[d.columns.intersection(a.columns).tolist()]],
                  ignore_index=True)
    d["family"] = d.instance.map(family)
    d["kkt_pass"] = d.kkt_pass.astype(str).str.lower().eq("true")
    for col in ("tol", "wall_time_s", "time_s", "iters", "rel_obj_err"):
        d[col] = pd.to_numeric(d[col])
    d["ok"] = d.kkt_pass & ~d.status.isin(["time_limit", "max_iter"])
    return d


def main_table(d: pd.DataFrame) -> pd.DataFrame:
    ref = d[d.label == "highs-simplex"].set_index(["instance", "tol"]).wall_time_s
    out = []
    for (fam, tol, lab), g in d.groupby(["family", "tol", "label"]):
        ok = g[g.ok]
        ratio = (ok.wall_time_s.values / ref.reindex(list(zip(ok.instance, ok.tol))).values) if len(ok) else []
        q = ok.wall_time_s.quantile([.25, .5, .75]) if len(ok) else pd.Series([np.nan] * 3)
        out.append({"family": fam, "tol": tol, "solver": lab, "success": f"{len(ok)}/{len(g)}",
                    "median_s": q.iloc[1], "q1_s": q.iloc[0], "q3_s": q.iloc[2],
                    "median_iters": ok.iters.median() if len(ok) else np.nan,
                    "max_rel_obj_err": ok.rel_obj_err.max() if len(ok) else np.nan,
                    "x_highs_simplex": float(np.nanmedian(ratio)) if len(ok) else np.nan})
    t = pd.DataFrame(out)
    t["solver"] = pd.Categorical(t.solver, ORDER, ordered=True)
    t["family"] = pd.Categorical(t.family, ["S", "real", "M"], ordered=True)
    return t.sort_values(["tol", "family", "solver"])


def fig_main(d: pd.DataFrame):
    fams = [("S", "S (5 seeds, ~9k vars)"), ("real", "Real case (56k vars)"), ("M", "M (5 seeds, ~280k vars)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True)
    for r, tol in enumerate([1e-4, 1e-6]):
        for c, (fam, title) in enumerate(fams):
            ax = axes[r, c]
            for y, lab in enumerate(ORDER):
                g = d[(d.family == fam) & (d.tol == tol) & (d.label == lab)]
                if g.empty:
                    continue
                ok, bad = g[g.ok], g[~g.ok]
                ax.scatter(ok.wall_time_s, np.full(len(ok), y), s=16, color=COLOR[lab], zorder=3,
                           edgecolor="white", linewidth=0.6)
                if len(ok):
                    ax.plot([ok.wall_time_s.median()] * 2, [y - .32, y + .32], color=COLOR[lab], lw=2)
                if len(bad):
                    ax.scatter(np.full(len(bad), 600), np.full(len(bad), y), marker="x", s=22,
                               color=COLOR[lab], zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(5e-3, 1.5e3)
            ax.axvline(600, color="#c3c2b7", lw=0.8, ls=":")
            ax.set_yticks(range(len(ORDER)), [NAME[s] for s in ORDER])
            ax.invert_yaxis() if c == 0 and r == 0 else None
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(title, fontsize=8.5, loc="left")
            if r == 1:
                ax.set_xlabel("wall time (s, log)")
        axes[r, 2].text(1.02, 0.5, f"tol $10^{{{int(np.log10(tol))}}}$", transform=axes[r, 2].transAxes,
                        rotation=-90, va="center", color=TEXT2)
    fig.text(0.01, 0.005, "dots: instances; bar: median of converged runs; ×: not converged within 600 s",
             color=TEXT2, fontsize=7)
    save(fig, "e1_main_wall_time")


# ---------------------------------------------------------------- E2 convergence
def fig_convergence(d: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, inst in zip(axes, ["real", "M_seed0"]):
        for lab in OURS:
            g = d[(d.instance == inst) & (d.label == lab) & (d.tol == 1e-6)]
            if g.empty or not Path(g.hpath.iloc[0]).exists():
                continue
            h = pd.read_csv(g.hpath.iloc[0])
            k = h[["primal_res", "dual_res", "gap"]].max(axis=1).cummin().clip(lower=1e-9)
            t = h.time.clip(lower=1e-3)
            ax.plot(t, k, color=COLOR[lab], lw=1.6, label=NAME[lab])
        ax.axhline(1e-6, color="#8a8984", lw=0.8, ls="--")
        ax.axhline(1e-4, color="#c3c2b7", lw=0.8, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("solver time (s, log)")
        ax.set_title({"real": "Real case", "M_seed0": "M_seed0"}[inst], fontsize=8.5, loc="left")
        ax.set_ylim(5e-10, 50)
    axes[0].set_ylabel("best max relative KKT error so far")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    save(fig, "e2_convergence")


# ---------------------------------------------------------------- E3 scaling
def scaling(d: pd.DataFrame):
    s = pd.read_csv(G / "scaling.csv") if (G / "scaling.csv").exists() else pd.DataFrame()
    base = d[(d.tol == 1e-4) & d.instance.isin(["S_seed0", "M_seed0"])]
    s = pd.concat([s, base[s.columns.intersection(base.columns)]], ignore_index=True) if len(s) else base
    s["kkt_pass"] = s.kkt_pass.astype(str).str.lower().eq("true")
    s["ok"] = s.kkt_pass & ~s.status.isin(["time_limit", "max_iter"])
    s["n"] = pd.to_numeric(s.n)
    rows = []
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for lab in ORDER:
        g = s[s.label == lab].sort_values("n")
        if g.empty:
            continue
        ok = g[g.ok]
        ls = "-" if lab in OURS else "--"
        ax.plot(ok.n, ok.wall_time_s, ls, marker="o", ms=4, color=COLOR[lab], label=NAME[lab], lw=1.6)
        bad = g[~g.ok]
        ax.scatter(bad.n, np.full(len(bad), 600), marker="x", s=26, color=COLOR[lab], zorder=3)
        fit = ok[ok.n >= 5e3]
        slope = np.polyfit(np.log10(fit.n), np.log10(fit.wall_time_s), 1)[0] if len(fit) >= 2 else np.nan
        rows.append({"solver": lab, "sizes_converged": len(ok), "sizes_tried": len(g),
                     "fitted_exponent": slope, "largest_converged_n": ok.n.max() if len(ok) else np.nan})
        for _, r in g.iterrows():
            rows[-1][f"t_{int(r.n)}"] = r.wall_time_s if r.ok else np.nan
    ax.axhline(600, color="#c3c2b7", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("variables (log)"); ax.set_ylabel("wall time to $10^{-4}$ (s, log)")
    bad = s[~s.ok]
    if len(bad):
        names = ", ".join(NAME[b].split(" (")[0] for b in ORDER if b in set(bad.label))
        ax.annotate(f"× not converged in 600 s:\n{names}", xy=(bad.n.max(), 600), xytext=(2.2e5, 2.2e3),
                    fontsize=6.5, color=TEXT2, ha="right", arrowprops=dict(arrowstyle="-", color="#8a8984", lw=0.6))
    ax.set_ylim(top=6e3)
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "e3_scaling")
    pd.DataFrame(rows).to_csv(TAB / "e3_scaling.csv", index=False)
    s.to_csv(TAB / "e3_scaling_runs.csv", index=False)


# ---------------------------------------------------------------- E4 PDHG ablation
def pdhg_ablation():
    p = pd.read_csv(G / "pdhg_ablation.csv")
    p["kkt_pass"] = p.kkt_pass.astype(str).str.lower().eq("true")
    p["ok"] = p.kkt_pass & ~p.status.isin(["time_limit", "max_iter"])
    p["family"] = p.instance.map(family)
    rows = []
    for (lab, tol), g in p.groupby(["label", "tol"], sort=False):
        r = {"variant": lab, "tol": tol}
        for fam in ["S", "real", "M"]:
            h = g[g.family == fam]
            ok = h[h.ok]
            r[f"{fam}_success"] = f"{len(ok)}/{len(h)}"
            r[f"{fam}_median_s"] = ok.wall_time_s.median() if len(ok) else np.nan
            r[f"{fam}_median_iters"] = ok.iters.median() if len(ok) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "e4_pdhg_ablation.csv", index=False)
    v = t[t.tol == 1e-6].reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, fam, title in zip(axes, ["S", "real", "M"], ["S (median of 5)", "Real case", "M_seed0"]):
        vals = v[f"{fam}_median_s"]
        lo, hi = np.nanmin(vals) * 0.5, np.nanmax(vals) * 8
        y = np.arange(len(v))
        ax.barh(y, vals.fillna(0), left=0, color=["#1baf7a" if x == "default" else "#9fd9c3" for x in v.variant],
                height=0.62)
        for yi, (val, succ) in enumerate(zip(vals, v[f"{fam}_success"])):
            if np.isfinite(val):
                txt = (f"{val:.0f} s" if val >= 10 else f"{val:.2g} s") + ("" if succ.split("/")[0] == succ.split("/")[1] else f" ({succ} conv.)")
                ax.text(val * 1.12, yi, txt, va="center", fontsize=6.5, color=TEXT2)
            else:
                ax.text(lo * 1.15, yi, "not converged in 300 s", va="center", fontsize=6.5, color=TEXT2)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("wall time to $10^{-6}$ (s, log)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(v)), v.variant)
    axes[0].invert_yaxis()
    save(fig, "e4_pdhg_ablation")


# ---------------------------------------------------------------- E5 sensitivity
def sensitivity():
    s = pd.read_csv(G / "sensitivity.csv")
    s["kkt_pass"] = s.kkt_pass.astype(str).str.lower().eq("true")
    s["ok"] = s.kkt_pass & ~s.status.isin(["time_limit", "max_iter"])
    defaults = {"cap_ratio": 1.3, "dmax_ms": 25.0, "batch_share": 0.3, "price_amplitude": 0.4}

    def parse(name):
        if name.startswith("S_seed"):
            return None, None
        key, val = name[2:].rsplit("_s", 1)[0].split("=")
        return key, float(val)

    s[["param", "value"]] = [parse(i) for i in s.instance]
    base = s[s.param.isna()]
    rows = []
    for p, dv in defaults.items():
        b = base.copy(); b["param"], b["value"] = p, dv
        rows.append(pd.concat([b, s[s.param == p]]))
    s2 = pd.concat(rows, ignore_index=True)
    s2 = s2[(s2.label != "admm") | (s2.tol == 1e-4)]
    t = (s2[s2.ok].groupby(["param", "value", "label"])
         .agg(median_s=("wall_time_s", "median"), median_iters=("iters", "median"),
              cost=("ref_obj", "median"), n=("n", "median")).reset_index())
    succ = s2.groupby(["param", "value", "label"]).ok.agg(lambda x: f"{x.sum()}/{len(x)}").rename("success")
    t = t.merge(succ.reset_index(), on=["param", "value", "label"], how="right")
    t.to_csv(TAB / "e5_sensitivity.csv", index=False)
    titles = {"cap_ratio": "capacity / peak demand", "dmax_ms": "latency limit (ms)",
              "batch_share": "batch share", "price_amplitude": "price amplitude"}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, (p, title) in zip(axes, titles.items()):
        for lab in ["simplex", "ipm", "pdhg", "admm", "highs-simplex"]:
            g = t[(t.param == p) & (t.label == lab)].sort_values("value")
            ax.plot(g.value, g.median_iters, marker="o", ms=3.5, lw=1.5, color=COLOR[lab],
                    ls="-" if lab in OURS else "--", label=NAME[lab] + (" ($10^{-4}$)" if lab == "admm" else ""))
        ax.axvline(defaults[p], color="#c3c2b7", lw=0.8, ls=":")
        ax.set_yscale("log"); ax.set_xlabel(title)
    axes[0].set_ylabel("iterations (median of 3 seeds, log)")
    axes[-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "e5_sensitivity")


# ---------------------------------------------------------------- E6 stability
def stability(d: pd.DataFrame):
    st = pd.read_csv(G / "stability.csv")
    st["kkt_pass"] = st.kkt_pass.astype(str).str.lower().eq("true")
    st["ok"] = st.kkt_pass & ~st.status.isin(["time_limit", "max_iter"])
    normal = pd.concat([st[~st.instance.str.contains("ill")],
                        d[(d.family == "S") & d.label.isin(st.label.unique())][st.columns]],
                       ignore_index=True)
    ill = st[st.instance.str.contains("ill")]
    rows = []
    for (lab, tol), g in normal.groupby(["label", "tol"]):
        ok = g[g.ok]
        h = ill[(ill.label == lab) & (ill.tol == tol)]
        hok = h[h.ok]
        rows.append({"solver": lab, "tol": tol, "S_success": f"{len(ok)}/{len(g)}",
                     "S_median_s": ok.wall_time_s.median(), "S_cv_time": ok.wall_time_s.std() / ok.wall_time_s.mean(),
                     "S_median_iters": ok.iters.median(), "S_cv_iters": ok.iters.std() / ok.iters.mean(),
                     "ill_success": f"{len(hok)}/{len(h)}", "ill_median_s": hok.wall_time_s.median(),
                     "ill_median_iters": hok.iters.median(), "ill_max_rel_obj_err": hok.rel_obj_err.max()})
    t = pd.DataFrame(rows)
    t["solver"] = pd.Categorical(t.solver, ORDER, ordered=True)
    t.sort_values(["tol", "solver"]).to_csv(TAB / "e6_stability.csv", index=False)


# ---------------------------------------------------------------- E9 application
def application():
    A = G / "application"
    if not (A / "summary.json").exists():
        return
    sh = pd.read_csv(A / "site_hour.csv")
    summ = json.load(open(A / "summary.json"))
    order = sh.groupby("site").capacity.first().sort_values(ascending=False).index.tolist()
    label = {"dalles": "The Dalles", "sanjose": "San Jose", "mesa": "Mesa", "midlothian": "Midlothian",
             "councilbluffs": "Council Bluffs", "ashburn": "Ashburn", "newyork": "New York"}
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.55, 1])
    ax = fig.add_subplot(gs[0, :])
    val = sh.pivot(index="site", columns="hour", values="capacity_value").loc[order]
    im = ax.imshow(val.values, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(order)), [label[s] for s in order])
    ax.set_xticks(range(0, 168, 24), [f"day {k + 1}" for k in range(7)])
    ax.grid(False)
    ax.set_title("Capacity shadow price ($ saved per extra unit of capacity, per hour)", fontsize=8.5, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    ax2 = fig.add_subplot(gs[1, 0])
    util = sh.assign(u=(sh.online + sh.batch) / sh.capacity).groupby("site").u.mean().loc[order]
    ax2.barh(range(len(order)), util.values, color="#2a78d6", height=0.6)
    for i, u in enumerate(util.values):
        ax2.text(u + 0.02, i, f"{u:.0%}", va="center", fontsize=6.5, color=TEXT2)
    ax2.set_yticks(range(len(order)), [label[s] for s in order]); ax2.invert_yaxis()
    ax2.set_xlim(0, 1.1); ax2.set_xlabel("mean utilization over the week"); ax2.grid(axis="y", visible=False)
    ax3 = fig.add_subplot(gs[1, 1])
    sw = pd.DataFrame(summ["latency_sweep"])
    sw = sw[sw.dmax_ms.notna()]
    ax3.plot(sw.dmax_ms, sw.total / 1e3, marker="o", ms=3.5, color="#2a78d6", lw=1.6)
    ax3.set_xlabel("latency limit $D_{max}$ (ms; 0 = nearest site only)")
    near, best = sw.total.iloc[0] / 1e3, sw.total.min() / 1e3
    ax3.text(60, best + 0.7 * (near - best), f"nearest site only: {near:.1f}k USD\n"
             f"limit ≥ 30 ms: {best:.1f}k USD (−{summ['saving_vs_nearest']['relative']:.0%})",
             ha="right", va="center", fontsize=6.5, color=TEXT2)
    ax3.set_ylabel("weekly cost (k USD)")
    save(fig, "e9_real_case")


def main():
    d = load_main()
    t = main_table(d)
    t.to_csv(TAB / "e1_main.csv", index=False)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    fig_main(d)
    fig_convergence(d)
    for fn in (lambda: scaling(d), pdhg_ablation, sensitivity, lambda: stability(d), application):
        try:
            fn()
        except FileNotFoundError as exc:
            print("skip:", exc)


if __name__ == "__main__":
    main()
