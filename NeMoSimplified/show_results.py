#!/usr/bin/env python3
"""Print validation metrics per epoch for every training run.

Reads the TensorBoard event files that NeMo writes under the experiments folder.

Usage:
    python show_results.py                      # all runs under /home/experiments
    python show_results.py /home/experiments/baseline
"""
import sys
from collections import defaultdict
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

METRICS = ['val_sisdr', 'val_pesq', 'val_estoi', 'val_loss']

root = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/experiments')
runs = defaultdict(list)
for f in sorted(root.rglob('events.out.tfevents.*')):
    runs[f.parent].append(f)

if not runs:
    raise SystemExit(f'No TensorBoard logs under {root}')

for run_dir, files in runs.items():
    rows = defaultdict(dict)  # global step -> {metric: value}
    for f in files:  # a resumed run writes several event files
        acc = EventAccumulator(str(f), size_guidance={'scalars': 0})
        acc.Reload()
        tags = acc.Tags()['scalars']
        for m in METRICS:
            if m in tags:
                for e in acc.Scalars(m):
                    rows[e.step][m] = e.value
    print(f'\n=== {run_dir.relative_to(root.parent)} ===')
    if not rows:
        print('  (no validation yet)')
        continue
    print('  epoch      step  ' + '  '.join(f'{m:>10}' for m in METRICS))
    best = max(rows.items(), key=lambda kv: kv[1].get('val_sisdr', float('-inf')))
    for i, (step, vals) in enumerate(sorted(rows.items())):
        cells = '  '.join(f'{vals[m]:10.3f}' if m in vals else f'{"-":>10}' for m in METRICS)
        mark = '  <- best' if step == best[0] else ''
        print(f'  {i:5d}  {step:8d}  {cells}{mark}')
