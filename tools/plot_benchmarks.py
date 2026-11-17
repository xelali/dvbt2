#!/usr/bin/env python3
"""Render the figure of docs/decoder-comparison.md. Requires matplotlib.

The numbers are the failed / processed FEC block counts of the tables in that document.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'docs/images'
OUT.mkdir(exist_ok=True)

# decoder: line style, marker
STYLE = {'dvbt2': ('-', 'o'), 'DecDVB-T 0.5.2': ('--', 's'), 'OnAir 4.2.0': (':', '^')}

SNR = [20, 21, 22, 23, 24, 25, 26, 27]
NOISE = {
    '(a) Added noise, input A': {
        'dvbt2': [(327, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503)],
        'DecDVB-T 0.5.2': [(1152, 1152), (1152, 1152), (3125, 7137), (2, 7137), (0, 7137), (0, 7137), (0, 7137), (0, 7137)],
        'OnAir 4.2.0': [(6591, 7320), (607, 6588), (0, 6954), (0, 7320), (0, 7320), (0, 7320), (0, 7320), (0, 7320)],
    },
    '(b) Added noise, input B': {
        'dvbt2': [(7503, 7503), (7501, 7503), (632, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503), (0, 7503)],
        'DecDVB-T 0.5.2': [(1152, 1152), (1152, 1152), (1152, 1152), (1152, 1152), (1152, 1152), (3651, 3717), (3391, 7137), (230, 7137)],
        'OnAir 4.2.0': [(6954, 6954), (6954, 6954), (7137, 7137), (4714, 6771), (453, 6588), (0, 7137), (0, 7137), (0, 7320)],
    },
}
DOPPLER_HZ = [0, 10, 20, 40]
DOPPLER = {
    'dvbt2': [(0, 6039), (0, 6039), (885, 6039), (5978, 6039)],
    'DecDVB-T 0.5.2': [(0, 5673), (1602, 5673), (3366, 5160), (1056, 1056)],
    'OnAir 4.2.0': [(0, 6039), (4000, 5673), (6039, 6039), (5673, 5673)],
}

plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 10, 'axes.linewidth': .7,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'svg.fonttype': 'path', 'svg.hashsalt': 'dvbt2-benchmarks',
})
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), facecolor='white', sharey=True)
fig.subplots_adjust(left=.065, right=.99, bottom=.27, top=.9, wspace=.08)

def draw(ax, x, series, title, xlabel):
    for name, counts in series.items():
        style, marker = STYLE[name]
        ax.plot(x, [100 * failed / blocks for failed, blocks in counts], label='dvbt2 (this work)' if name == 'dvbt2' else name, color='black',
                ls=style, marker=marker, mfc='white', mew=.8, lw=1.2, ms=5, clip_on=False, zorder=3)
    ax.set(title=title, xlabel=xlabel, xticks=x, ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.tick_params(direction='in', top=True, right=True, width=.7, length=3)

for ax, (title, series) in zip(axes, NOISE.items()):
    draw(ax, SNR, series, title, 'Added-noise SNR setting (dB)')
draw(axes[2], DOPPLER_HZ, DOPPLER, '(c) Moving echo', 'Maximum Doppler (Hz)')
axes[0].set_ylabel('Failed FEC blocks (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=8, loc='lower center', ncol=3, handlelength=3, columnspacing=2.5)
fig.savefig(OUT / 'performance.svg', metadata={'Date': None}, facecolor='white')
