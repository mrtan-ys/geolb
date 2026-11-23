"""Original-problem KKT histories: no smoothing, and no discarded timeout tails."""
import numpy as np
import pandas as pd
from simplex_plot_style import ROOT, BLUE, ORANGE, plt, save

fig, axes = plt.subplots(3, 1, figsize=(5.5, 6.4))
for ax, name in zip(axes, ['S_seed0', 'real', 'M_seed0']):
    history = pd.read_csv(ROOT / f'results/simplex_check/{name}__simplex.csv')
    error = history[['primal_res', 'dual_res', 'gap']].max(axis=1)
    ax.semilogy(history.time, np.maximum(error, 1e-16), color=BLUE, label=name)
    ax.axhline(1e-6, color=ORANGE, linestyle='--', linewidth=.9, label='tolerance')
    ax.set_ylabel('Max relative KKT error')
    ax.set_xlabel('Solver time excluding metric evaluation (s)')
    ax.legend(frameon=False)
save(fig, 'convergence')
