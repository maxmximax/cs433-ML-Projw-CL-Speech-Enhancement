#!/usr/bin/env python3
"""Build NeMo train/val/test manifests from a folder of clean/noisy pairs.

Expects the layout written by create_data_noisetype_name.py:
    <data_root>/audio/<split>/clean/<name>.wav
    <data_root>/audio/<split>/noisy/<name>.wav

All pairs are pooled and re-split by speaker, so no speaker is in two splits.
With --holdout-noises, train and validation use the remaining noise types
and test uses only the held-out types, within those same speaker splits.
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
from collections import Counter, defaultdict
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
parser.add_argument('--holdout-noises', nargs='+', metavar='TYPE',
                    help='noise types reserved for test (requires a separate --out-dir)')
parser.add_argument('--snr-thresholds', type=float, nargs=2, default=[0.0, 7.0], metavar=('LOW', 'HIGH'),
                    help='SNR cut points in dB: hard < LOW <= medium < HIGH <= easy')
args = parser.parse_args()
if args.holdout_noises and not args.out_dir:
    parser.error('--holdout-noises requires --out-dir')
snr_low, snr_high = sorted(args.snr_thresholds)


def difficulty(snr):
    if snr < snr_low:
        return 'hard'
    if snr < snr_high:
        return 'medium'
    return 'easy'

root = Path(args.data_root).resolve()
out_dir = Path(args.out_dir).resolve() if args.out_dir else root
if args.holdout_noises and out_dir == root:
    parser.error('--holdout-noises requires an --out-dir different from data_root')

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

split_items = {
    name: [item for spk in split_speakers for item in by_speaker[spk]]
    for name, split_speakers in splits.items()
}
if args.holdout_noises:
    all_items = [item for items in by_speaker.values() for item in items]
    if any('noise_type' not in item for item in all_items):
        raise SystemExit('Noise holdout requires _noise=TYPE_snr=VALUE on every paired clip.')
    available = {item['noise_type'] for item in all_items}
    held_out = set(args.holdout_noises)
    if held_out - available:
        raise SystemExit(f'Unknown holdout types: {sorted(held_out - available)}. Available: {sorted(available)}')
    seen = available - held_out
    if not seen:
        raise SystemExit('Reserve at least one noise type for train and validation.')
    for name, items in split_items.items():
        allowed = held_out if name == 'test' else seen
        filtered = [item for item in items if item['noise_type'] in allowed]
        missing = allowed - {item['noise_type'] for item in filtered}
        if not filtered or (name != 'val' and missing):
            raise SystemExit(f'{name}: no clips for {sorted(missing)} with this speaker split. '
                             'Adjust --seed, --val, or --test.')
        split_items[name] = filtered

out_dir.mkdir(parents=True, exist_ok=True)
for name, items in split_items.items():
    path = out_dir / f'dataset_{name}.json'
    with open(path, 'w') as f:
        for item in items:
            f.write(json.dumps(item) + '\n')
    hours = sum(item['duration'] for item in items) / 3600
    n_speakers = len({item['speaker'] for item in items})
    print(f'{name:5s}: {n_speakers:3d} speakers, {len(items):5d} files, {hours:.2f} h -> {path}')
    counts = {level: sum(item.get('difficulty') == level for item in items) for level in ('easy', 'medium', 'hard')}
    print(f'       difficulty: {counts}')
    if args.holdout_noises:
        print(f"       noise types: {dict(sorted(Counter(item['noise_type'] for item in items).items()))}")

if skipped:
    print(f'Skipped {skipped} noisy files with no matching clean file')
print('Example speaker ids (check they look like speakers, not sentences):', sorted(by_speaker)[:10])
