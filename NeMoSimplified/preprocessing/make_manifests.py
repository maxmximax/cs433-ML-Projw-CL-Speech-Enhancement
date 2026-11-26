#!/usr/bin/env python3
"""Build NeMo train/val/test manifests from a folder of clean/noisy pairs.

Expects the layout written by create_data_noisetype_name.py:
    <data_root>/audio/<split>/clean/<name>.wav
    <data_root>/audio/<split>/noisy/<name>.wav

All pairs are pooled and re-split by speaker, so no speaker is in two splits.
Each manifest line also keeps speaker, noise_type and snr (parsed from the
file name) so a curriculum sampler can use them later; NeMo ignores extra keys.
It also gets a difficulty label from the SNR (defaults: hard < 0 dB <= medium
< 7 dB <= easy; change with --snr-thresholds).

Usage:
    python preprocessing/make_manifests.py /path/to/pvqd_enh_chime
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument('data_root')
parser.add_argument('--out-dir', default=None, help='where to write dataset_*.json (default: data_root)')
parser.add_argument('--speaker-regex', default=r'^([^_]+)',
                    help='regex applied to the file name; group 1 is the speaker id')
parser.add_argument('--val', type=float, default=0.1, help='fraction of speakers for validation')
parser.add_argument('--test', type=float, default=0.1, help='fraction of speakers for test')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--snr-thresholds', type=float, nargs=2, default=[0.0, 7.0], metavar=('LOW', 'HIGH'),
                    help='SNR cut points in dB: hard < LOW <= medium < HIGH <= easy')
args = parser.parse_args()
snr_low, snr_high = sorted(args.snr_thresholds)


def difficulty(snr):
    if snr < snr_low:
        return 'hard'
    if snr < snr_high:
        return 'medium'
    return 'easy'

root = Path(args.data_root).resolve()
out_dir = Path(args.out_dir).resolve() if args.out_dir else root
out_dir.mkdir(parents=True, exist_ok=True)

noisy_files = sorted(root.glob('**/noisy/*.wav'))
if not noisy_files:
    raise SystemExit(f'No */noisy/*.wav files under {root}')

meta_re = re.compile(r'_noise=(?P<noise>[^_]+)_snr=(?P<snr>-?\d+(?:\.\d+)?)')
by_speaker = defaultdict(list)
skipped = 0
for noisy in noisy_files:
    clean = noisy.parent.parent / 'clean' / noisy.name
    if not clean.exists():
        skipped += 1
        continue
    match = re.search(args.speaker_regex, noisy.name)
    speaker = match.group(1) if match else 'unknown'
    info = sf.info(str(noisy))
    item = {
        'noisy_filepath': str(noisy),
        'speech_filepath': str(clean),
        'duration': round(info.frames / info.samplerate, 3),
        'speaker': speaker,
    }
    meta = meta_re.search(noisy.stem)
    if meta:
        item['noise_type'] = meta['noise']
        item['snr'] = float(meta['snr'])
        item['difficulty'] = difficulty(item['snr'])
    by_speaker[speaker].append(item)

speakers = sorted(by_speaker)
if len(speakers) < 3:
    raise SystemExit(f'Only {len(speakers)} speaker id(s) found with --speaker-regex {args.speaker_regex!r}. '
                     f'Example file name: {noisy_files[0].name}. Adjust the regex.')

random.Random(args.seed).shuffle(speakers)
n_test = max(1, round(len(speakers) * args.test))
n_val = max(1, round(len(speakers) * args.val))
splits = {
    'test': speakers[:n_test],
    'val': speakers[n_test:n_test + n_val],
    'train': speakers[n_test + n_val:],
}

for name, split_speakers in splits.items():
    items = [item for spk in split_speakers for item in by_speaker[spk]]
    path = out_dir / f'dataset_{name}.json'
    with open(path, 'w') as f:
        for item in items:
            f.write(json.dumps(item) + '\n')
    hours = sum(item['duration'] for item in items) / 3600
    print(f'{name:5s}: {len(split_speakers):3d} speakers, {len(items):5d} files, {hours:.2f} h -> {path}')
    counts = {level: sum(item.get('difficulty') == level for item in items) for level in ('easy', 'medium', 'hard')}
    print(f'       difficulty: {counts}')

if skipped:
    print(f'Skipped {skipped} noisy files with no matching clean file')
print('Example speaker ids (check they look like speakers, not sentences):', sorted(by_speaker)[:10])
