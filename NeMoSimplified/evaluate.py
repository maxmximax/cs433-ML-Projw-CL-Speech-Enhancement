#!/usr/bin/env python3
"""Score models per condition: overall, per speaker group, per difficulty level and per noise type.

Each model cleans every clip of a manifest, and the output is compared with the
clean speech using SI-SDR, PESQ and ESTOI (same functions and settings as
validation in predictive.yaml). The noisy input is scored too, as the
"do nothing" reference.

Speaker groups (healthy / pathological / unknown) come from the Diagnosis column
of PVQD's Demographics.xlsx (see curriculum/speakers.py). Each table row also shows
the mean input SNR of its clips, since groups with noisier input score lower anyway.

A model is given as name=path:
  - a run folder (EXP_DIR): its best checkpoint is used, i.e. the -EMA.ckpt with
    the highest val_sisdr (validation runs on the EMA weights, so that is the
    model the val scores describe)
  - a .nemo file: used as it is (predictive.nemo = pretrained, no fine-tuning)

Usage (from NeMoSimplified/, venv active):
    python evaluate.py /home/data/pvqd_enh_chime/dataset_val.json \\
        pretrained=predictive.nemo \\
        baseline=/home/experiments/baseline \\
        easy_first=/home/experiments/easy_first
Options:
    --delta       print improvement over the noisy input instead of raw scores
    --csv PATH    per-clip scores (default: eval_<split>.csv next to the manifest)
    --arch PATH   .nemo that defines the network for checkpoints (default: predictive.nemo)
    --demographics PATH  PVQD Demographics.xlsx
                  (default: <manifest folder>/Ratings Spreadsheets/Demographics.xlsx)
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

from curriculum.difficulty import LEVEL_NAMES, snr_to_level
from curriculum.speakers import GROUPS, default_demographics, load_speaker_groups, speaker_group
from nemo.collections.audio.models import PredictiveAudioToAudioModel

FS = 16000
METRICS = {'sisdr': 'SI-SDR (dB)', 'pesq': 'PESQ', 'estoi': 'ESTOI'}
LEVEL_LABELS = {'easy': 'easy (>=7 dB)', 'medium': 'medium (0-7 dB)', 'hard': 'hard (<0 dB)'}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

parser = argparse.ArgumentParser()
parser.add_argument('manifest', help='dataset_val.json or dataset_test.json')
parser.add_argument('models', nargs='+', help='name=path, path = run folder or .nemo file')
parser.add_argument('--delta', action='store_true', help='show improvement over the noisy input')
parser.add_argument('--csv', default=None, help='per-clip output CSV')
parser.add_argument('--arch', default='predictive.nemo', help='.nemo that defines the network')
parser.add_argument('--demographics', default=None, help='PVQD Demographics.xlsx (speaker groups)')
args = parser.parse_args()

manifest = Path(args.manifest)
out_csv = Path(args.csv) if args.csv else manifest.with_name(f'eval_{manifest.stem.replace("dataset_", "")}.csv')

demographics = Path(args.demographics) if args.demographics else default_demographics(manifest)
if demographics.exists():
    speaker_groups = load_speaker_groups(demographics)
else:
    print(f'WARNING: {demographics} not found, every speaker counts as unknown')
    speaker_groups = {}


def best_checkpoint(run_dir):
    """The -EMA.ckpt with the highest val_sisdr in its file name."""
    ckpts = list(Path(run_dir).glob('**/checkpoints/*-EMA.ckpt'))
    if not ckpts:
        raise SystemExit(f'{run_dir}: no -EMA.ckpt found')

    def val_sisdr(path):
        m = re.search(r'val_sisdr=(-?[\d.]+)', path.name)
        return float(m.group(1)) if m else float('-inf')

    return max(ckpts, key=val_sisdr)


def load_model(name, path):
    path = Path(path)
    if path.suffix == '.nemo':
        model = PredictiveAudioToAudioModel.restore_from(str(path), map_location='cpu')
        source = path
    else:
        source = best_checkpoint(path)
        model = PredictiveAudioToAudioModel.restore_from(args.arch, map_location='cpu')
        state = torch.load(source, map_location='cpu', weights_only=False)['state_dict']
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise SystemExit(f'{source}: {len(missing)} weights missing, e.g. {missing[:3]}')
    print(f'  {name:<12} {source}', flush=True)
    return model.eval().to(DEVICE)


def load_audio(path):
    audio, fs = sf.read(path, dtype='float32')
    if fs != FS:
        raise SystemExit(f'{path}: sample rate {fs}, expected {FS}')
    if audio.ndim > 1:
        audio = audio[:, 0]
    return torch.from_numpy(audio)


@torch.inference_mode()
def enhance(model, noisy):
    signal = noisy.to(DEVICE)[None, None, :]  # (batch=1, channel=1, time)
    length = torch.tensor([signal.shape[-1]], device=DEVICE)
    output, _ = model(input_signal=signal, input_length=length)
    return output[0, 0].cpu()


def score(estimate, clean):
    return {
        'sisdr': scale_invariant_signal_distortion_ratio(estimate, clean).item(),
        'pesq': perceptual_evaluation_speech_quality(estimate, clean, FS, 'wb').item(),
        'estoi': short_time_objective_intelligibility(estimate, clean, FS, extended=True).item(),
    }


# 1. Load the models ("noisy" = no model, the reference)
print(f'Loading models on {DEVICE}:')
models = {'noisy': None}
for spec in args.models:
    if '=' not in spec:
        raise SystemExit(f'"{spec}": expected name=path')
    name, path = spec.split('=', 1)
    models[name] = load_model(name, path)

# 2. Clean and score every clip with every model
items = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
rows = []
for i, item in enumerate(items, 1):
    noisy, clean = load_audio(item['noisy_filepath']), load_audio(item['speech_filepath'])
    n = min(len(noisy), len(clean))
    noisy, clean = noisy[:n], clean[:n]
    info = {
        'file': Path(item['noisy_filepath']).name,
        'speaker': item['speaker'],
        'group': speaker_group(speaker_groups, item['speaker']),
        'noise_type': item['noise_type'],
        'snr': item['snr'],
        'level': LEVEL_NAMES[snr_to_level(item['snr'])],
    }
    for name, model in models.items():
        estimate = noisy if model is None else enhance(model, noisy)
        rows.append({'model': name, **info, **score(estimate, clean)})
    if i % 25 == 0 or i == len(items):
        print(f'  scored {i}/{len(items)} clips', flush=True)

with out_csv.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


# 3. One table per metric: rows = groups of clips, columns = models
def mean(values):
    return sum(values) / len(values)


def print_table(metric):
    groups = [('all', lambda r: True)]
    groups += [(g, lambda r, g=g: r['group'] == g) for g in GROUPS]
    groups += [(LEVEL_LABELS[lvl], lambda r, lvl=lvl: r['level'] == lvl) for lvl in LEVEL_NAMES.values()]
    groups += [(noise, lambda r, noise=noise: r['noise_type'] == noise)
               for noise in sorted({r['noise_type'] for r in rows})]

    kind = 'improvement over noisy' if args.delta else 'higher is better'
    print(f'\n=== {METRICS[metric]}, {kind} ===')
    print(f'{"clips":<16} {"n":>4} {"SNR in":>7}  ' + '  '.join(f'{m:>11}' for m in models))
    for label, keep in groups:
        selected = [r for r in rows if keep(r)]
        if not selected:
            continue
        snr_in = mean([float(r['snr']) for r in selected if r['model'] == 'noisy'])
        per_model = defaultdict(list)
        for r in selected:
            per_model[r['model']].append(r[metric])
        means = {m: mean(per_model[m]) for m in models}
        if args.delta:
            means = {m: v - means['noisy'] for m, v in means.items()}
        print(f'{label:<16} {len(selected) // len(models):>4} {snr_in:>7.2f}  '
              + '  '.join(f'{means[m]:11.3f}' for m in models))
        if label in ('all', GROUPS[-1]) or label.startswith('hard'):
            print()


print(f'\nManifest: {manifest}')
for metric in METRICS:
    print_table(metric)
print(f'\nPer-clip scores: {out_csv}')
