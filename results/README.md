# Results

The scores behind the report's tables, one row per (model, clip). The headline numbers are below; the CSV files let you recompute any of them.

## Test set at a glance (Table I of the report)

175 clips from 30 speakers never seen in training or validation. Mean over clips; higher is better for all three metrics. Settings (learning rate, checkpoint, stage length) were chosen on validation, and each model was scored on the test set once.

- **SI-SDR** (dB): how close the enhanced waveform is to the clean speech.
- **PESQ**: predicted perceived quality, about 1 (bad) to 4.5 (excellent).
- **ESTOI**: predicted intelligibility, 0 to 1.

| Model | Runs in `RESULTS.md` | SI-SDR (dB) | PESQ | ESTOI |
|---|---|---|---|---|
| Noisy input (no enhancement) | | 4.49 | 1.22 | 0.547 |
| Pretrained, not fine-tuned | | 12.35 | 1.85 | 0.739 |
| Fine-tuned, shuffled (mean of 3 seeds) | 5, 14, 16 | 14.10 | 2.06 | 0.767 |
| Fine-tuned, easy-first (mean of 3 seeds) | 6, 15, 17 | 14.11 | 2.06 | 0.768 |
| Fine-tuned, hard-first (mean of 2 seeds) | 22, 23 | 13.99 | 2.02 | 0.762 |
| From scratch, shuffled | 7 | 12.36 | 1.79 | 0.706 |
| From scratch, easy-first | 9 | 12.28 | 1.81 | 0.712 |
| From scratch, hard-first | 26 | 12.02 | 1.79 | 0.710 |

What these numbers show:

- **Fine-tuning helps:** +1.75 dB SI-SDR over the pretrained model.
- **Ordering the data by difficulty does not:** easy-first minus shuffled is +0.004 dB (95% CI [-0.036, 0.046]); hard-first is 0.11 dB lower.
- **Fine-tuning narrows the healthy/pathological gap** (SI-SDR gain on healthy speakers minus gain on pathological speakers) from 3.65 dB for the pretrained model to 1.92 dB for the shuffled fine-tuned model (speaker-level 95% CIs [1.65, 6.10] and [0.66, 3.24] dB), and neither curriculum order changes it.

The full analyses (per noise type, per SNR level, per speaker group, confidence intervals) and the leave-one-noise-out results (Table II) are in [`../RESULTS.md`](../RESULTS.md).

## Files

| File | Split | Models (`model` column) |
|---|---|---|
| `eval_test_final.csv` | test | `noisy`, `pretrained`, `base_s0`-`base_s2` (shuffled), `easy_s0`-`easy_s2` (easy-first), `scr_base`, `scr_easy` (from scratch) |
| `eval_test_final.txt` | test | the same run as tables: every model by speaker group, SNR level and noise type, plus the checkpoint each model was loaded from |
| `eval_test_hard_first.csv` | test | `noisy`, `run22`-`run23` (hard-first, lr 1e-5), `run24`-`run25` (hard-first, lr 3e-5), `run26` (from scratch, hard-first) |
| `eval_val_lr1e-5_seeds.csv` / `.txt` | validation (178 clips) | `noisy`, `base_s0`-`base_s2`, `easy_s0`-`easy_s2`: the seed comparison used to choose models |
| `eval_val_groups_dev.csv` | validation | the same plus `pretrained`: healthy/pathological gap on validation |

Model names and runs in `RESULTS.md`: `base_s0`/`s1`/`s2` = runs 5/14/16, `easy_s0`/`s1`/`s2` = runs 6/15/17 (`_s0` had no fixed seed, `_s1` and `_s2` used `SEED=1` and `SEED=2`), `scr_base` = run 7, `scr_easy` = run 9, `runNN` = run NN.

The hard-first runs were scored in a separate job on the same 175 clips (its `noisy` rows are identical to those in `eval_test_final.csv`). Table I uses runs 22-23 (lr 1e-5, the rate chosen on validation for all fine-tuning); runs 24-25 (lr 3e-5) are kept for completeness.

Model-curriculum results are in [`../RESULTS_MODEL_CL.md`](../RESULTS_MODEL_CL.md).

## Columns

`model`, `file` (clip name: `<speaker>_<utterance>_noise=<type>_snr=<dB>.wav`), `speaker`, `noise_type` (BUS bus, CAF cafe, PED pedestrian area, STR street), `snr` (input SNR in dB), `level` (easy >= 7 dB, medium 0-7 dB, hard < 0 dB), `sisdr` (dB), `pesq` (wideband), `estoi` (0 to 1).

Speaker groups (healthy / pathological) are not stored here. They come from the dataset's `Demographics.xlsx` and are recomputed by the scripts.

## Recomputing

Healthy/pathological gap with speaker-level confidence intervals (test set, SI-SDR). `DATA` is the dataset folder, which is not in this repository (see the root README):

```bash
cd NeMoSimplified
python group_gap.py "$DATA/Ratings Spreadsheets/Demographics.xlsx" ../results/eval_test_final.csv \
  --avg 'shuffled=base_s\d' --avg 'easy_first=easy_s\d' \
  --pair pretrained,shuffled --pair easy_first,shuffled --pair scr_easy,scr_base
```

Add `../results/eval_test_hard_first.csv --avg 'hard_first=run2[23]'` for the hard-first runs, and `--metric pesq` or `--metric estoi` for the other metrics.
