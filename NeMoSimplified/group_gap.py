#!/usr/bin/env python3
"""Healthy vs pathological gap, with speaker-level bootstrap intervals.

Reads the per-clip CSVs written by evaluate.py and prints, for each model, the mean
score and the mean gain over the noisy input for healthy and pathological speakers,
and the gap = healthy gain - pathological gain. Speakers are resampled within each
group (bootstrap), so clips of the same speaker are not treated as independent.

Speaker groups are recomputed from the speaker id with curriculum/speakers.py, so a
CSV written without the demographics sheet still works.

Usage (from NeMoSimplified/):
    python group_gap.py DEMOGRAPHICS.xlsx CSV [CSV ...] [options]

    --avg NAME=REGEX   merge models whose name matches REGEX into one row NAME,
                       averaging per clip (e.g. three seeds of one schedule)
    --pair A,B         95% interval of gap(A) - gap(B), same speaker draws for both
    --metric M         sisdr (default), pesq or estoi
    --boot N           bootstrap draws (default 10000)

Example (test set, the report's Table and Section IV-B):
    python group_gap.py "$DATA/Ratings Spreadsheets/Demographics.xlsx" eval_test_final.csv \\
        --avg shuffled='base_s.' --avg easy_first='easy_s.' \\
        --pair pretrained,shuffled --pair easy_first,shuffled
"""
import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum.speakers import HEALTHY, PATHOLOGICAL, load_speaker_groups, speaker_group  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('demographics', help='PVQD Demographics.xlsx')
parser.add_argument('csvs', nargs='+', help='per-clip CSVs from evaluate.py')
parser.add_argument('--avg', action='append', default=[], metavar='NAME=REGEX')
parser.add_argument('--pair', action='append', default=[], metavar='A,B')
parser.add_argument('--metric', default='sisdr', choices=['sisdr', 'pesq', 'estoi'])
parser.add_argument('--boot', type=int, default=10000, help='bootstrap draws (at least 1)')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
if args.boot < 1:
    parser.error('--boot must be at least 1')

groups = load_speaker_groups(args.demographics)
merges = [(name, re.compile(rx)) for name, rx in (a.split('=', 1) for a in args.avg)]

# scores[model][clip] = list of values (several when --avg merges models); clip -> (speaker, group)
scores = defaultdict(lambda: defaultdict(list))
clips = {}
seen = set()
for path in args.csvs:
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if (row['model'], row['file']) in seen:   # the same model and clip in two CSVs
                continue
            seen.add((row['model'], row['file']))
            model = next((name for name, rx in merges if rx.fullmatch(row['model'])), row['model'])
            scores[model][row['file']].append(float(row[args.metric]))
            clips[row['file']] = (row['speaker'], speaker_group(groups, row['speaker']))
if 'noisy' not in scores:
    raise SystemExit('no "noisy" rows in the CSVs: cannot compute gains')
for model, per_clip in scores.items():
    missing = set(clips) - set(per_clip)
    if missing:
        raise SystemExit(f'model {model} has no score for {len(missing)} clip(s), e.g. {sorted(missing)[0]}')
    counts = {len(v) for v in per_clip.values()}
    if len(counts) > 1:
        raise SystemExit(f'model {model}: clips have different numbers of merged runs {sorted(counts)}')
scores = {m: {c: sum(v) / len(v) for c, v in per_clip.items()} for m, per_clip in scores.items()}
noisy = scores['noisy']

clips_of = defaultdict(list)          # (group, speaker) -> clips
for clip, (speaker, group) in clips.items():
    clips_of[(group, speaker)].append(clip)
speakers = {g: [k for k in clips_of if k[0] == g] for g in (HEALTHY, PATHOLOGICAL)}


def mean_score_and_gain(model, clip_list):
    values = [scores[model][c] for c in clip_list]
    gains = [scores[model][c] - noisy[c] for c in clip_list]
    return sum(values) / len(values), sum(gains) / len(gains)


def gap(model, healthy_clips, pathological_clips):
    return mean_score_and_gain(model, healthy_clips)[1] - mean_score_and_gain(model, pathological_clips)[1]


def all_clips(group):
    return [c for k in speakers[group] for c in clips_of[k]]


rng = random.Random(args.seed)
draws = []                            # the same speaker resamples are reused for every model
for _ in range(args.boot):
    h = [c for k in rng.choices(speakers[HEALTHY], k=len(speakers[HEALTHY])) for c in clips_of[k]]
    p = [c for k in rng.choices(speakers[PATHOLOGICAL], k=len(speakers[PATHOLOGICAL])) for c in clips_of[k]]
    draws.append((h, p))


def interval(values):
    """95% percentile interval (nearest rank, symmetric for any number of draws)."""
    values = sorted(values)
    last = len(values) - 1
    return values[round(0.025 * last)], values[round(0.975 * last)]


H, P = all_clips(HEALTHY), all_clips(PATHOLOGICAL)
print(f'metric: {args.metric}, {args.boot} speaker-bootstrap draws, seed {args.seed}')
print(f'healthy: {len(speakers[HEALTHY])} speakers / {len(H)} clips, '
      f'pathological: {len(speakers[PATHOLOGICAL])} speakers / {len(P)} clips '
      f'(unknown diagnosis left out)')
print(f'noisy input: healthy {mean_score_and_gain("noisy", H)[0]:.2f}, '
      f'pathological {mean_score_and_gain("noisy", P)[0]:.2f}\n')

print('| Model | Healthy | Healthy gain | Pathological | Pathological gain | Gap | Gap 95% CI |')
print('|---|---|---|---|---|---|---|')
for model in scores:
    if model == 'noisy':
        continue
    hv, hg = mean_score_and_gain(model, H)
    pv, pg = mean_score_and_gain(model, P)
    lo, hi = interval([gap(model, h, p) for h, p in draws])
    print(f'| {model} | {hv:.2f} | {hg:+.2f} | {pv:.2f} | {pg:+.2f} | {hg - pg:.2f} | [{lo:.2f}, {hi:.2f}] |')

if args.pair:
    print('\n| Comparison | Gap A - gap B | 95% CI (paired) |')
    print('|---|---|---|')
    for pair in args.pair:
        a, b = pair.split(',')
        point = gap(a, H, P) - gap(b, H, P)
        lo, hi = interval([gap(a, h, p) - gap(b, h, p) for h, p in draws])
        print(f'| {a} - {b} | {point:+.2f} | [{lo:+.2f}, {hi:+.2f}] |')
