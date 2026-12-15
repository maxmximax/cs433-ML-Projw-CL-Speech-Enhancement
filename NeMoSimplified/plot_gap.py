#!/usr/bin/env python3
"""Figure: SI-SDR gain of healthy vs pathological speakers, per model (report Fig. 1).

For each model, plots the mean SI-SDR gain over the noisy input (enhanced minus noisy,
averaged over clips) for healthy and for pathological test speakers, with 95% intervals
from resampling speakers within each group, and writes the gap (healthy minus
pathological) next to each row. Seeds of one schedule are averaged per clip first.

Usage (from NeMoSimplified/):
    python plot_gap.py DEMOGRAPHICS.xlsx ../results/eval_test_final.csv \
        ../results/eval_test_hard_first.csv -o ../results/fig_gap.pdf
"""
import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum.speakers import HEALTHY, PATHOLOGICAL, load_speaker_groups, speaker_group  # noqa: E402

# Row label -> regex over the model names in the CSVs (seeds averaged per clip).
ROWS = [
    ('Pretrained', r'^pretrained$'),
    ('Fine-tuned, shuffled', r'^base_s\d$'),
    ('Fine-tuned, easy-first', r'^easy_s\d$'),
    ('Fine-tuned, hard-first', r'^run2[23]$'),
]
COLORS = {HEALTHY: '#257de0', PATHOLOGICAL: '#f47230'}
TEXT, TEXT2 = '#191919', '#666666'

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('demographics')
parser.add_argument('csvs', nargs='+')
parser.add_argument('-o', '--out', default='fig_gap.pdf')
parser.add_argument('--boot', type=int, default=10000)
args = parser.parse_args()

groups = load_speaker_groups(args.demographics)
scores = defaultdict(dict)  # model -> file -> sisdr
speaker_of = {}
for path in args.csvs:
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            scores[r['model']][r['file']] = float(r['sisdr'])
            speaker_of[r['file']] = r['speaker']
noisy = scores['noisy']


def gains(regex):
    """file -> SI-SDR gain over noisy, averaged over the matching models."""
    models = [m for m in scores if re.match(regex, m)]
    assert models, f'no model matches {regex}'
    files = set.intersection(*(set(scores[m]) for m in models))
    assert len(files) == len(noisy), f'{regex}: {len(files)} clips, expected {len(noisy)}'
    return {f: sum(scores[m][f] for m in models) / len(models) - noisy[f] for f in files}


by_group = defaultdict(lambda: defaultdict(list))  # group -> speaker -> files
for f, spk in speaker_of.items():
    by_group[speaker_group(groups, spk)][spk].append(f)


def mean_over(gain, speakers):
    vals = [gain[f] for s in speakers for f in by_group_files[s]]
    return sum(vals) / len(vals)


by_group_files = {s: fs for g in by_group.values() for s, fs in g.items()}
rng = random.Random(0)
draws = []
for _ in range(args.boot):
    draws.append({g: [rng.choice(list(by_group[g])) for _ in by_group[g]] for g in (HEALTHY, PATHOLOGICAL)})

rows = []
for label, regex in ROWS:
    gain = gains(regex)
    point = {g: mean_over(gain, list(by_group[g])) for g in (HEALTHY, PATHOLOGICAL)}
    boot = {g: sorted(mean_over(gain, d[g]) for d in draws) for g in (HEALTHY, PATHOLOGICAL)}
    lo, hi = int(0.025 * args.boot), int(0.975 * args.boot) - 1
    ci = {g: (boot[g][lo], boot[g][hi]) for g in boot}
    rows.append((label, point, ci))
    print(f'{label:24s} healthy {point[HEALTHY]:.2f} {ci[HEALTHY]}  pathological '
          f'{point[PATHOLOGICAL]:.2f} {ci[PATHOLOGICAL]}  gap {point[HEALTHY] - point[PATHOLOGICAL]:.2f}')

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': TEXT2,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.labelcolor': TEXT})
fig, ax = plt.subplots(figsize=(3.5, 1.9))
for i, (label, point, ci) in enumerate(rows):
    y = len(rows) - 1 - i
    h, p = point[HEALTHY], point[PATHOLOGICAL]
    ax.plot([p, h], [y, y], color='#c8c8c8', lw=2, zorder=1, solid_capstyle='butt')
    for g, v in ((HEALTHY, h), (PATHOLOGICAL, p)):
        ax.errorbar(v, y, xerr=[[v - ci[g][0]], [ci[g][1] - v]], fmt='none', ecolor=COLORS[g],
                    elinewidth=1, capsize=2, zorder=2)
        ax.scatter(v, y, s=36, color=COLORS[g], edgecolor='white', linewidth=1.2, zorder=3)
    ax.text(12.35, y, f'{h - p:.2f} dB', va='center', ha='left', color=TEXT, fontsize=7.5)
ax.text(12.35, len(rows) - 0.45, 'Gap', va='center', ha='left', color=TEXT2, fontsize=7.5)
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
ax.set_xlim(4, 12.3)
ax.set_ylim(-0.6, len(rows) - 0.25)
ax.set_xlabel('SI-SDR gain over noisy input (dB)')
ax.grid(axis='x', color='#ececec', lw=0.6)
ax.set_axisbelow(True)
for side in ('top', 'right', 'left'):
    ax.spines[side].set_visible(False)
ax.tick_params(axis='y', length=0)
handles = [plt.Line2D([], [], marker='o', ls='none', color=COLORS[g], markeredgecolor='white',
                      markersize=6, label=g.capitalize()) for g in (HEALTHY, PATHOLOGICAL)]
ax.legend(handles=handles, loc='lower left', frameon=False, fontsize=7.5, handletextpad=0.2,
          borderaxespad=0.1)
fig.savefig(args.out, bbox_inches='tight')
fig.savefig(str(Path(args.out).with_suffix('.png')), dpi=300, bbox_inches='tight')
print('wrote', args.out)
