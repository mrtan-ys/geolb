"""Shared style and paths for member A's reproducible figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simplex_figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                     'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'pdf.fonttype': 42, 'savefig.dpi': 300,
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE = '#0072B2', '#D55E00'


def save(fig, name):
    fig.tight_layout()
    for fmt in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{fmt}', bbox_inches='tight')
    plt.close(fig)
