"""Draw Figure 3 from the M5 scores using Matias Quiroz's plotting code.

By default the input is the manuscript's 50 aggregate score rows. To use a
fresh refit, pass --scores output/m5/m5_scores.csv. The Overall row weights
all 154 series equally across the 13 forecast origins.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

LEVELS = [str(i) for i in range(1, 10)] + ['Overall']
LABELS = ['Total sales (1)', 'State (3)', 'Store (10)', 'Category (3)',
          'Department (7)', 'State × category (9)', 'State × department (21)',
          'Store × category (30)', 'Store × department (70)', 'Overall (154)']
COMPARISONS = [('AutoARTFIMA', 'AutoARIMA'),
               ('AutoARTFIMA-X', 'AutoARTFIMA'), ('ARTFIMA-X', 'ARIMA-X')]
METRICS = ['RMSSE', 'CRPS']

def relative_reductions(csv_path):
    """Compute 100*(score_B-score_A)/score_B from aggregate score table."""
    scores = {}
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = (row['level'].strip(), row['method'].strip())
            if key in scores:
                raise ValueError(f'Duplicate score row: {key}')
            values = np.array([float(row[m]) for m in METRICS])
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f'Invalid scores for {key}: {values}')
            scores[key] = values
    out = []
    for a, b in COMPARISONS:
        aa = np.array([scores[level, a] for level in LEVELS])
        bb = np.array([scores[level, b] for level in LEVELS])
        if np.any(bb <= 0):
            raise ValueError(f'Baseline {b} must have strictly positive scores')
        out.append((100 * (bb-aa)/bb).T)
    return np.array(out)


def plot(reductions, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.titlesize': 9, 'axes.linewidth': .6,
                         'xtick.major.size': 3, 'xtick.major.width': .5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    # Physical dimensions and axes positions measured from the original PDF.
    w, h = 577.743774, 322.111237  # points
    fig = plt.figure(figsize=(w/72, h/72))
    axes = []
    xstarts = [109.383751, 274.855194, 440.326599]
    xzeros = [131.488342, 283.984650, 460.859558]
    scales = [35.360764/4, 34.126923/10, 37.645966/8]
    ticks = [[0,4,8,12], [0,10,20,30], [0,8,16]]
    width, bottom, height = 132.377144, 251.371246, 221.400024
    y = np.arange(10)
    for j, (a, b) in enumerate(COMPARISONS):
        ax = fig.add_axes([xstarts[j]/w, (h-bottom)/h, width/w, height/h],
                          sharey=axes[0] if axes else None)
        axes.append(ax)
        for sep in np.arange(.5, 9, 1):
            ax.axhline(sep, color='.88', lw=.33, zorder=0)
        ax.axhline(8.5, color='.45', lw=1, zorder=1)
        ax.axvline(0, color='.38', lw=.85, zorder=1)
        ax.plot(reductions[j,0], y-.11, 'o', color='#1f77b4',
                markersize=4.5, linestyle='none', label='RMSSE', zorder=3)
        ax.plot(reductions[j,1], y+.11, 'D', color='#ff7f0e',
                markersize=3.6, linestyle='none', label='CRPS', zorder=3)
        lo = (xstarts[j]-xzeros[j])/scales[j]
        hi = lo + width/scales[j]
        if reductions[j].min() >= lo and reductions[j].max() <= hi:
            ax.set_xticks(ticks[j]); ax.set_xlim(lo, hi)
        else:
            vmin = min(0., float(reductions[j].min()))
            vmax = max(0., float(reductions[j].max()))
            pad = max(1., .08*(vmax-vmin))
            ax.set_xlim(min(lo,vmin-pad), max(hi,vmax+pad))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(9.6,-.6)
        ax.set_title(f'({chr(97+j)}) {a}\nvs {b}', pad=6)
        ax.set_yticks(y, LABELS)
        ax.tick_params(axis='y', length=0, pad=3.5, labelleft=(j==0))
        ax.tick_params(axis='x', pad=3.5)
        for spine in ('left','right','top'):
            ax.spines[spine].set_visible(False)
    axes[0].get_yticklabels()[-1].set_fontweight('bold')
    center = (xstarts[0]+xstarts[-1]+width)/(2*w)
    fig.text(center, (h-281.89624)/h, 'Relative reduction in score (%)',
             ha='center', va='baseline', fontsize=8.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(center,(h-308.44623)/h),
               ncol=2, frameon=False, fontsize=9, handlelength=1.2,
               handletextpad=.8, columnspacing=2.0)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix('.pdf'))
    fig.savefig(output.with_suffix('.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, default=Path(__file__).parent/'results/m5_scores.csv',
                        help='CSV with the per-level and overall forecast scores')
    parser.add_argument('--output', type=Path, default=Path('m5_relative_improvements.pdf'))
    args = parser.parse_args()
    reductions = relative_reductions(args.scores)
    plot(reductions, args.output)
    for (a,b), values in zip(COMPARISONS, reductions):
        print(f'{a} vs {b}: overall RMSSE {values[0,-1]:.2f}%, CRPS {values[1,-1]:.2f}%')
