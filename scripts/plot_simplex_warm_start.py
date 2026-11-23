"""Paired cold/warm reoptimization after site/hour electricity-price perturbations."""
import pandas as pd
from simplex_plot_style import ROOT, BLUE, ORANGE, plt, save

frame = pd.read_csv(ROOT / 'results/simplex_ablation.csv')
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7))
for ax, experiment in zip(axes, ['price_1%', 'price_5%']):
    subset = frame[frame.experiment == experiment]
    for instance, group in subset.groupby('instance'):
        group = group.set_index('mode').loc[['cold', 'warm']]
        ax.plot([0, 1], group.time_s, color='0.65', linewidth=.8)
        for x, (mode, row), color in zip([0, 1], group.iterrows(), [BLUE, ORANGE]):
            accepted = mode == 'cold' or row.warm_start_accepted == True
            marker = 'o' if row.status == 'optimal' and accepted else 'x'
            ax.scatter(x, row.time_s, color=color, marker=marker, s=23, zorder=3)
    ax.set_xticks([0, 1], ['Cold start', 'Warm start'])
    ax.set_xlim(-.25, 1.25)
    ax.set_yscale('log')
    ax.set_ylabel('Reoptimization time (s)')
    ax.set_xlabel('Electricity price variation: ±' + experiment.split('_')[1])
save(fig, 'warm_start')
