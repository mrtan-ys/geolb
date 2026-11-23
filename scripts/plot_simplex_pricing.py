"""Paired five-seed pricing comparison, showing each measured run."""
import pandas as pd
from simplex_plot_style import ROOT, BLUE, ORANGE, plt, save

frame = pd.read_csv(ROOT / 'results/simplex_ablation.csv')
frame = frame[frame.experiment == 'pricing']
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7))
for ax, metric, label in zip(axes, ['time_s', 'iters'], ['Solver time (s)', 'Pivot count']):
    for instance, group in frame.groupby('instance'):
        group = group.set_index('mode').loc[['dantzig', 'bland']]
        ax.plot([0, 1], group[metric], color='0.65', linewidth=.8)
        for x, (_, row), color in zip([0, 1], group.iterrows(), [BLUE, ORANGE]):
            ax.scatter(x, row[metric], color=color,
                       marker='o' if row.status == 'optimal' else 'x', s=23, zorder=3)
    ax.set_xticks([0, 1], ['Dantzig + fallback', 'Bland'])
    ax.tick_params(axis='x', labelsize=7)
    ax.set_xlim(-.25, 1.25)
    ax.set_ylabel(label)
    ax.set_yscale('log')
save(fig, 'pricing')
