#!/usr/bin/env python3
"""Score the noisy input against the clean speech, with no model applied.

This is the "do nothing" reference: a model's improvement is its score minus
this one (delta SI-SDR, delta PESQ, delta ESTOI, as in Alina's paper). It uses the
same torchmetrics functions and settings as validation in predictive.yaml.

Prints the mean overall and per noise type, SNR range and speaker group, and
writes one row per file to a CSV (useful later as a difficulty score).

Usage:
    python score_noisy.py /home/data/pvqd_enh_chime/dataset_val.json
    python score_noisy.py /home/data/pvqd_enh_chime/dataset_test.json --csv noisy_test.csv
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch
from torchmetrics.functional.audio import (
    perceptual_evaluation_speech_quality,
    scale_invariant_signal_distortion_ratio,
    short_time_objective_intelligibility,
)

FS = 16000
METRICS = ['sisdr', 'pesq', 'estoi']

parser = argparse.ArgumentParser()
parser.add_argument('manifest', help='NeMo manifest (dataset_val.json or dataset_test.json)')
parser.add_argument('--csv', default=None, help='per-file output (default: noisy_scores_<split>.csv next to the manifest)')
args = parser.parse_args()

manifest = Path(args.manifest)
items = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
out_csv = Path(args.csv) if args.csv else manifest.with_name(f'noisy_scores_{manifest.stem.replace("dataset_", "")}.csv')


def load(path):
    audio, fs = sf.read(path, dtype='float32')
    if fs != FS:
        raise SystemExit(f'{path}: sample rate {fs}, expected {FS}')
    if audio.ndim > 1:
        audio = audio[:, 0]
    return torch.from_numpy(audio)


def snr_bin(snr):
    for lo, hi in [(-6, 0), (0, 5), (5, 10), (10, 15)]:
        if lo <= snr < hi:
            return f'[{lo:+d}, {hi:+d}) dB'
    return 'other'


rows = []
for i, item in enumerate(items, 1):
    noisy, clean = load(item['noisy_filepath']), load(item['speech_filepath'])
    n = min(len(noisy), len(clean))
    noisy, clean = noisy[:n], clean[:n]
    row = {
        'file': Path(item['noisy_filepath']).name,
        'speaker': item.get('speaker', ''),
        'group': re.match(r'[A-Za-z]+', item.get('speaker', '?')).group(0).upper() if item.get('speaker') else '?',
        'noise_type': item.get('noise_type', '?'),
        'snr': item.get('snr', float('nan')),
        'sisdr': scale_invariant_signal_distortion_ratio(noisy, clean).item(),
        'pesq': perceptual_evaluation_speech_quality(noisy, clean, FS, 'wb').item(),
        'estoi': short_time_objective_intelligibility(noisy, clean, FS, extended=True).item(),
    }
    rows.append(row)
    if i % 50 == 0 or i == len(items):
        print(f'  scored {i}/{len(items)}', flush=True)

with out_csv.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def table(title, key, order=None):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    print(f'\n{title:<16} {"files":>6}  ' + '  '.join(f'{m:>7}' for m in METRICS))
    for name in sorted(groups, key=order):
        rs = groups[name]
        means = [sum(r[m] for r in rs) / len(rs) for m in METRICS]
        print(f'{name:<16} {len(rs):>6}  ' + '  '.join(f'{v:7.3f}' for v in means))


print(f'\nNoisy input vs clean speech: {manifest}')
table('Overall', lambda r: 'all')
table('Noise type', lambda r: r['noise_type'])
table('Input SNR', lambda r: snr_bin(r['snr']), order=lambda b: float(b[1:b.index(',')]) if b != 'other' else 99)
table('Speaker group', lambda r: r['group'])
print(f'\nPer-file scores written to {out_csv}')
