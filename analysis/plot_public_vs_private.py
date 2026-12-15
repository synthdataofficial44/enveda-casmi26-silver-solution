"""Draw docs/public_vs_private.png: public vs private score of our 48 distinct submissions.

    python3 analysis/plot_public_vs_private.py [output.png]      (numpy, pandas, matplotlib)

Methods
1. Scores of our 50 most recent Kaggle submissions (Dec 2-14), copied from the Submissions page after the competition ended.
2. Two resubmissions of identical notebook output are left out, which leaves 48 distinct submissions.
3. Each submission is one point: public score (31 % of the test molecules) against private score (69 %), MRR@25.
4. Kaggle shows scores rounded to 0.001; points are jittered by up to 0.0004 on both axes, inside that rounding, so that
   equal scores stay visible.
5. Groups by marker: earlier experiments on the public 0.51x-0.52x notebooks, variants on the public 0.531 notebook, and
   the two notebooks with the W3 rank-1 unlock; rings mark the two final picks.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 9, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'savefig.dpi': 400, 'savefig.bbox': 'tight'})

df = pd.read_csv(HERE.parent / 'results' / 'submissions.csv')
df = df[~df['what_it_is'].str.contains('resubmission', na=False)].copy()
df['group'] = np.where(df.what_it_is.str.contains('W3'), 'w3', np.where(df.what_it_is.str.startswith('earlier experiment'), 'early', 'base'))
rng = np.random.default_rng(7)
df['x'] = df.public + rng.uniform(-0.0004, 0.0004, len(df))
df['y'] = df.private + rng.uniform(-0.0004, 0.0004, len(df))

fig, ax = plt.subplots(figsize=(7.2, 4.6))
style = {'early': dict(marker='o', color='#8C8C8C', label='earlier experiments (public 0.51x-0.52x notebooks)', s=34, zorder=2),
         'base': dict(marker='s', color='#0072B2', label='variants on the public 0.531 notebook', s=34, zorder=3),
         'w3': dict(marker='D', color='#D55E00', label='with the W3 rank-1 unlock', s=60, zorder=4)}
for g in ('early', 'base', 'w3'):
    d = df[df.group == g]
    st = style[g]
    ax.scatter(d.x, d.y, marker=st['marker'], s=st['s'], color=st['color'], edgecolor='white', linewidth=0.6, alpha=0.95,
               zorder=st['zorder'], label=st['label'])
picks = df[df.final_pick == 'yes']
ax.scatter(picks.x, picks.y, s=190, facecolor='none', edgecolor='black', linewidth=1.1, zorder=5, label='final pick')


def lab(name, text, dx, dy, ha='left'):
    r = df[df.submission == name].iloc[0]
    ax.annotate(text, xy=(r.x, r.y), xytext=(r.x + dx, r.y + dy), ha=ha, va='center', fontsize=10,
                arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=0.7, shrinkA=2, shrinkB=4), zorder=6)


lab('casmi26-v174e-nr1-k1lock-it17-u3', 'k1lock + Iter17 + W3', -0.0050, 0.0000, ha='right')
lab('v175e-nr1', 'k1lock + W3', -0.0045, -0.0016, ha='right')
lab('casmi26-v166e-nr1-k1lock-it17', 'k1lock + Iter17', 0.0012, 0.0045)
lab('casmi26-v157e-nr1-k1lock', 'k1lock', 0.0022, 0.0028)
lab('casmi26-v152e-nr1-base', 'public 0.531 notebook,\ncode unchanged', 0.0020, -0.0058)
lab('casmi26-v147e-rowh-k2ol-aw', 'lowest private', 0.0020, -0.0004)
ax.set_xlabel('Public score (MRR@25 on 31 % of the test molecules)')
ax.set_ylabel('Private score (MRR@25 on 69 %)')
ax.set_title('Our public climb (0.513 to 0.534) barely moved private; W3 added 0.015')
ax.margins(0.06)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.4, columnspacing=1.2)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'docs' / 'public_vs_private.png'
fig.savefig(out)
print('wrote', out)
