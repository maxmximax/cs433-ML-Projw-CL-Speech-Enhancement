# Results

## Noise holdout experiment

The local PVQD + CHiME dataset contains four noise types (BUS, CAF, PED and STR). The commands below use BUS, CAF and PED for fine-tuning and validation, and hold out STR for testing. For a 7/3 experiment, use paired audio covering ten noise types and pass the three test labels to `--holdout-noises`. The manifest builder reports the types and clip counts in each split.

Run from `NeMoSimplified/` in the training environment. All three runs start from the same pretrained checkpoint and select their best checkpoint on the same validation speakers. The manifest builder keeps speakers disjoint across splits. Use a fresh experiment directory for a new split because the training launcher resumes existing runs.

```bash
DATA_ROOT="$(realpath ../pvqd_enh_chime)"
MANIFESTS="$HOME/data/pvqd_holdout_str"
RUNS="$HOME/experiments/pvqd_holdout_str"
CKPT="$(realpath predictive.nemo)"

python preprocessing/make_manifests.py "$DATA_ROOT" \
  --out-dir "$MANIFESTS" --holdout-noises STR

for strategy in baseline easy_first hard_first; do
  curriculum="$strategy"
  if [ "$strategy" = baseline ]; then curriculum=null; fi
  CKPT="$CKPT" EXP_DIR="$RUNS/$strategy" CURRICULUM="$curriculum" \
    BATCH=1 EPOCHS=30 LR=1e-5 STAGE_EPOCHS=3 SEED=0 \
    bash train_gnoto.sh "$MANIFESTS" finetune || break
done
```

On Kuma, create `slurm_logs/` and replace the `bash train_gnoto.sh` invocation with `sbatch --job-name="holdout_$strategy" scitas/train_kuma.sbatch`. Once all three runs finish, score the same held-out clips for all methods. The evaluator prints overall and per-noise SI-SDR, PESQ and ESTOI and writes per-clip scores.

```bash
python evaluate.py "$MANIFESTS/dataset_test.json" \
  "baseline=$RUNS/baseline" "easy_first=$RUNS/easy_first" "hard_first=$RUNS/hard_first" \
  --arch "$CKPT" --csv "$RUNS/eval_test.csv" \
  --demographics "$DATA_ROOT/Ratings Spreadsheets/Demographics.xlsx"
```

Held-out labels are unseen during fine-tuning and model selection. Exposure during pretraining depends on the checkpoint's training data.

### Held-out STR results, 12 Dec 2026

On Kuma, all three runs were evaluated on the same 38 STR clips after fine-tuning on BUS, CAF and PED with seed 0. The best EMA checkpoints were selected by SI-SDR on the validation split.

| Method | Best epoch | SI-SDR (dB) | PESQ | ESTOI |
|---|---:|---:|---:|---:|
| Noisy input | — | 4.122 | 1.165 | 0.516 |
| Baseline | 4 | 13.449 | **2.033** | **0.758** |
| Easy first | 7 | **13.507** | 2.006 | 0.756 |
| Hard first | 7 | 13.311 | 1.977 | 0.752 |

Easy first led baseline by 0.058 dB SI-SDR overall and by 0.178 dB on the 10 clips below 0 dB input SNR. Baseline had the highest overall PESQ and ESTOI. These scores describe one seed and one held-out noise type. The demographics workbook was unavailable during evaluation, so speaker-group scores are omitted.

Per-clip scores on Kuma are in `~/experiments/pvqd_holdout_str/eval_test.csv`.

### Four-noise holdout results

Each split uses the other three noise types for fine-tuning and validation, with the same speaker assignments as the standard split. Each method uses seed 0. The STR row below uses the retry report. Its hard-first ESTOI is 0.751, compared with 0.752 in the original STR report above.

Each cell lists SI-SDR (dB), PESQ, and ESTOI. The pooled row weights each split by its test clip count and is approximate because the source means were rounded.

| Held out | Clips | Noisy | Baseline | Easy-first | Hard-first |
|---|---:|---|---|---|---|
| BUS | 43 | 4.662 / 1.369 / 0.706 | 15.749 / 2.347 / 0.868 | 15.794 / 2.356 / 0.870 | 15.665 / 2.322 / 0.865 |
| CAF | 44 | 4.135 / 1.165 / 0.493 | 14.253 / 1.980 / 0.725 | 14.190 / 1.971 / 0.722 | 14.136 / 1.963 / 0.724 |
| PED | 50 | 4.917 / 1.170 / 0.481 | 12.613 / 1.846 / 0.715 | 12.626 / 1.852 / 0.714 | 12.441 / 1.826 / 0.711 |
| STR | 38 | 4.122 / 1.165 / 0.516 | 13.449 / 2.033 / 0.758 | 13.507 / 2.006 / 0.756 | 13.311 / 1.977 / 0.751 |
| Pooled | 175 | 4.485 / 1.217 / 0.547 | 13.977 / 2.043 / 0.764 | 13.989 / 2.039 / 0.763 | 13.848 / 2.015 / 0.761 |

Easy-first minus baseline SI-SDR is +0.045 dB (BUS), −0.063 dB (CAF), +0.013 dB (PED), and +0.058 dB (STR). The clip-weighted difference is about +0.012 dB. The baseline leads on pooled PESQ and ESTOI and exceeds hard-first on all three metrics in every split.

Kuma reports are in `/scratch/doupeux/experiments/pvqd_holdout_retry2/{BUS,PED,STR}/eval_test.txt` and `/scratch/doupeux/experiments_archive/pvqd_holdout_all/CAF/eval_test.txt`.

## Summary table

All numbers are on the **validation set** (178 clips, 30 speakers the model never trains on), at the **best epoch** of each run.
Test-set numbers (run once, 7 Dec) are in "Test set: final evaluation" at the end.
Δ = run minus noisy input (how much the model improved the audio).

| Run | Curriculum | Epochs done | Best epoch | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---|---|---|---|---|---|
| Noisy input (no model) | – | – | – | 3.63 | 1.16 | 0.511 | 0 | 0 | 0 |
| 0. Pretrained only (no fine-tuning) | – | 0 | – | 11.47 | 1.71 | 0.688 | +7.85 | +0.56 | +0.177 |
| 1. Baseline | none (shuffle) | 24 (early stop) | 3 | 13.15 | 1.87 | 0.716 | +9.53 | +0.71 | +0.205 |
| 2. Easy first | easy_first, 3 ep/stage | 30 (all) | 10 | 13.04 | 1.86 | 0.714 | +9.41 | +0.70 | +0.203 |
| 3. Hard first | hard_first, 3 ep/stage | 29 (through epoch 28) | 8 | 12.975 | 1.853 | 0.713 | +9.35 | +0.69 | +0.202 |
| 4. Model curriculum | 1 to 3 res. blocks, 10 ep/stage | 30 (all) | 21 | 12.77 | 1.83 | 0.705 | +9.15 | +0.67 | +0.194 |
| 5. Baseline, lr 1e-5 (Kuma) | none (shuffle) | 25 (early stop) | 4 | 13.26 | 1.89 | 0.721 | +9.64 | +0.74 | +0.210 |
| 6. Easy first, lr 1e-5 (Kuma) | easy_first, 3 ep/stage | 27 (early stop) | 6 | **13.29** | 1.91 | 0.723 | +9.66 | +0.76 | +0.212 |
| 7. From scratch, baseline (Kuma) | none (shuffle) | 135 (early stop) | 34 | 11.61 | 1.66 | 0.661 | +7.99 | +0.50 | +0.150 |
| 8. From scratch, easy first (Kuma) | easy_first, 100 ep/stage | 302 (early stop) | 201 | 11.15 | 1.66 | 0.654 | +7.53 | +0.50 | +0.143 |
| 9. From scratch, easy first (Kuma) | easy_first, 20 ep/stage | 142 (early stop) | 41 | 11.57 | 1.67 | 0.662 | +7.94 | +0.51 | +0.151 |
| 10. Baseline, lr 3e-6 (Kuma) | none (shuffle) | 30 (all) | 10 | 13.23 | 1.88 | 0.720 | +9.60 | +0.73 | +0.209 |
| 11. Easy first, lr 3e-6 (Kuma) | easy_first, 3 ep/stage | 30 (all) | 11 | 13.25 | 1.89 | 0.721 | +9.62 | +0.74 | +0.210 |
| 12. Baseline, lr 3e-5 (Kuma) | none (shuffle) | 25 (early stop) | 4 | **13.29** | 1.89 | 0.723 | +9.66 | +0.74 | +0.212 |
| 13. Easy first, lr 3e-5 (Kuma) | easy_first, 3 ep/stage | 25 (early stop) | 4 | 13.22 | 1.88 | 0.722 | +9.59 | +0.72 | +0.211 |
| 14. Baseline, lr 1e-5, seed 1 (Kuma) | none (shuffle) | 25 (early stop) | 4 | 13.26 | 1.89 | 0.721 | +9.63 | +0.73 | +0.210 |
| 15. Easy first, lr 1e-5, seed 1 (Kuma) | easy_first, 3 ep/stage | 28 (early stop) | 7 | 13.27 | 1.91 | 0.722 | +9.64 | +0.75 | +0.211 |
| 16. Baseline, lr 1e-5, seed 2 (Kuma) | none (shuffle) | 26 (early stop) | 5 | 13.26 | 1.89 | 0.721 | +9.63 | +0.73 | +0.210 |
| 17. Easy first, lr 1e-5, seed 2 (Kuma) | easy_first, 3 ep/stage | 28 (early stop) | 7 | 13.27 | 1.90 | 0.723 | +9.64 | +0.74 | +0.212 |
| **Baseline, lr 1e-5, mean of 3 (runs 5, 14, 16)** | none (shuffle) | – | – | 13.26 ± 0.003 | 1.89 | 0.721 | +9.63 | +0.73 | +0.210 |
| **Easy first, lr 1e-5, mean of 3 (runs 6, 15, 17)** | easy_first, 3 ep/stage | – | – | 13.28 ± 0.008 | 1.91 | 0.723 | +9.65 | +0.75 | +0.212 |
| 18. Baseline, lr 3e-5, seed 1 (Kuma) | none (shuffle) | 24 (early stop) | 3 | 13.30 | 1.91 | 0.724 | +9.67 | +0.75 | +0.213 |
| 19. Easy first, lr 3e-5, seed 1 (Kuma) | easy_first, 3 ep/stage | 28 (early stop) | 7 | 13.23 | 1.89 | 0.721 | +9.60 | +0.73 | +0.210 |
| 20. Baseline, lr 3e-5, seed 2 (Kuma) | none (shuffle) | 24 (early stop) | 3 | 13.28 | 1.89 | 0.722 | +9.65 | +0.73 | +0.211 |
| 21. Easy first, lr 3e-5, seed 2 (Kuma) | easy_first, 3 ep/stage | 25 (early stop) | 4 | 13.23 | 1.88 | 0.720 | +9.60 | +0.72 | +0.209 |
| **Baseline, lr 3e-5, mean of 3 (runs 12, 18, 20)** | none (shuffle) | – | – | 13.29 ± 0.009 | 1.90 | 0.723 | +9.66 | +0.74 | +0.212 |
| **Easy first, lr 3e-5, mean of 3 (runs 13, 19, 21)** | easy_first, 3 ep/stage | – | – | 13.23 ± 0.008 | 1.88 | 0.721 | +9.60 | +0.72 | +0.210 |
| 22. Hard first, lr 1e-5, seed 1 (Kuma) | hard_first, 3 ep/stage | 28 | 7 | 13.14 | 1.86 | 0.717 | +9.51 | +0.70 | +0.206 |
| 23. Hard first, lr 1e-5, seed 2 (Kuma) | hard_first, 3 ep/stage | 28 | 7 | 13.15 | 1.87 | 0.717 | +9.52 | +0.71 | +0.206 |
| 24. Hard first, lr 3e-5, seed 1 (Kuma) | hard_first, 3 ep/stage | 25 | 4 | 13.11 | 1.84 | 0.717 | +9.48 | +0.68 | +0.206 |
| 25. Hard first, lr 3e-5, seed 2 (Kuma) | hard_first, 3 ep/stage | 24 | 3 | 13.11 | 1.84 | 0.716 | +9.48 | +0.68 | +0.205 |
| 26. From scratch, hard first (Kuma) | hard_first, 20 ep/stage | 145 | 44 | 11.33 | 1.64 | 0.658 | +7.70 | +0.48 | +0.147 |
| (bug) Easy only | stuck on easy, see run 1b | 5 (stopped) | 0 | 12.86 | 1.82 | 0.714 | +9.23 | +0.67 | +0.203 |

---

## How to read the numbers

**Where they come from.** After every training epoch, the model cleans all 178 validation clips. Each cleaned clip is compared with the original clean recording, and the scores are averaged. The model never trains on these clips, so this measures how well it works on new speakers.

| Metric | Range | Better | What it measures, simply |
|---|---|---|---|
| **SI-SDR** (dB) | about −10 to 25+ | higher | How close the output waveform is to the clean speech, ignoring volume. It's "clean speech energy vs. leftover noise + distortion energy", in decibels. **+3 dB ≈ the leftover error is halved; +10 dB ≈ it's 10× smaller.** Our main metric (early stopping and "best" use it). |
| **PESQ** | 1 to 4.5 | higher | A program that predicts what human listeners would rate the **quality** (1 = bad, 4.5 = perfect). Sensitive to artifacts like robotic or "watery" sound. We use the wideband version (16 kHz). |
| **ESTOI** | 0 to 1 | higher | Predicts **intelligibility**: roughly the share of words a listener would understand. 0.5 = hard to follow, 0.9 = almost everything clear. |
| **val_loss** | ≥ 0 | lower | The training objective on the validation clips: mean squared error between output and clean waveform. Tiny values (0.001) because audio samples are small numbers. Only useful to compare epochs within one run. |
| **Δ (delta)** | – | higher | Metric of the cleaned audio minus metric of the noisy input. This is how Alina's paper reports results. |

Other words in the tables:
- **epoch**: one pass of 1,410 training clips. **step**: one weight update (1 clip, since batch = 1), so 1,410 steps per epoch.
- **best epoch**: the epoch with the highest val SI-SDR. That checkpoint is the one we keep and report.
- **early stop**: training ends after 20 epochs with no new best SI-SDR (setting in `predictive.yaml`).

**Careful when comparing.** The val set is small (178 clips) and we have one run per setting. Differences of a few hundredths of a dB can be pure chance. Look at the whole curve and at PESQ/ESTOI too, not only the single best number.

**Where to get the numbers** (on GNoto, from `NeMoSimplified/`, venv active):
- Per-epoch table of a run: `python show_results.py /home/experiments/<run>`
- Noisy-input reference, also per noise type / SNR range: `cat /home/noisy_val.txt` (made with `score_noisy.py`)

**Noisy input per SNR range** (val set), to see what each difficulty level looks like before cleaning:

| Input SNR | Clips | SI-SDR | PESQ | ESTOI |
|---|---|---|---|---|
| −6 to 0 dB (≈ hard) | 57 | −2.96 | 1.06 | 0.319 |
| 0 to 5 dB | 44 | 2.28 | 1.09 | 0.457 |
| 5 to 10 dB | 43 | 7.15 | 1.19 | 0.630 |
| 10 to 15 dB | 34 | 11.94 | 1.37 | 0.753 |

---

## Run log

### 1. Baseline (no curriculum), 30 Nov
- **Settings:** fine-tune `predictive.nemo`, normal shuffle, `BATCH=1`, `EPOCHS=30`, lr 1e-4.
- **Folder / log:** `/home/experiments/baseline`, `/home/baseline.log`
- **Ran:** 09:15 → 10:58, ~4.4 min/epoch. Stopped by early stopping after 24 epochs (epochs 0–23).
- **Result:** best SI-SDR **13.15 dB at epoch 3** (PESQ 1.87, ESTOI 0.716).

| Epoch | 0 | 3 (best) | 10 | 23 (last) |
|---|---|---|---|---|
| SI-SDR | 13.05 | 13.15 | 12.96 | 12.82 |

- **Takeaway:** fine-tuning on our data helps a lot overall (pretrained only: 11.47 → 13.15, **+1.7 dB**), but almost all of it comes in the **first epoch** (13.05). After that it adds only ~0.1 dB, peaks at epoch 3, then slowly gets worse (overfitting: 1,410 clips is little data).

### 1b. Easy only (accidental, bug), 30 Nov
- **What happened:** first easy-first launch (11:06). Because of `strategy: ddp`, Lightning wrapped our sampler and `set_epoch` never reached it, so every epoch used **easy clips only**. Stopped at 11:27 after epochs 0–4. Fixed in `0c807e5`.
- **Folder / log:** `/home/experiments/easy_only_4ep`, `/home/easy_only_4ep.log`
- **Result (useful anyway):** training on easy clips only makes validation **worse every epoch**:

| Epoch | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Easy only | 12.86 | 12.80 | 12.67 | 12.53 |
| Baseline | 13.05 | 13.12 | 13.13 | 13.15 |

- **Takeaway:** easy clips alone don't teach the model what it needs for the harder val clips; it drifts away from them. Expect the easy-first run to also dip during epochs 0–2.

### 2. Easy first, 30 Nov
- **Settings:** same as baseline + `CURRICULUM=easy_first STAGE_EPOCHS=3`.
- **Folder / log:** `/home/experiments/easy_first`, `/home/easy_first.log`
- **Ran:** 11:28 (relaunch with the fix) → ~13:40, all 30 epochs (early stopping didn't trigger: best at epoch 10, so it would have stopped at 30 anyway).
- **Schedule:** epochs 0–2 easy only (509 clips), 3–5 easy + medium (974), 6–29 all 1,410.
- **Check:** `grep "\[curriculum\]" /home/easy_first.log` → the epoch number must go up each line (0, 1, 2, then `levels [0, 1]` at 3).
- **Verified 11:44:** epochs 0–2 `levels [0]` (509 clips), epoch 3 `levels [0, 1]` (974 clips) ✓
- **So far** (val SI-SDR): epoch 0 = 12.97, 1 = 12.85, 2 = 12.70 (easy-only stage: same downward drift as run 1b, baseline was 13.05 → 13.13).
- **Result:** best SI-SDR **13.04 dB at epoch 10** (PESQ 1.86, ESTOI 0.714). Baseline: 13.15 at epoch 3.

| Epoch | 0 | 2 | 3 (medium in) | 5 | 6 (all in) | 8 | 10 (best) | 20 | 29 (last) |
|---|---|---|---|---|---|---|---|---|---|
| Easy first | 12.97 | 12.70 | 12.86 | 12.96 | 12.90 | 13.03 | 13.04 | 12.85 | 12.74 |
| Baseline | 13.05 | 13.13 | 13.15 | 13.03 | 13.07 | 12.99 | 12.96 | – | – |

- **Takeaway:** the easy-only stage pulls the score down (12.97 → 12.70). It recovers once medium and hard clips come in, peaking at epoch 10, but **never reaches the baseline's best** (−0.12 dB). Then it overfits like the baseline. With this setup, easy-first doesn't help; it mostly delays learning by ~7 epochs.

---

### 3. Hard first, 30 Nov

- **Settings** — Fine-tune `predictive.nemo` with `BATCH=1`, `EPOCHS=30`, `CURRICULUM=hard_first`, and `STAGE_EPOCHS=3`, as specified in the launch command.
- **Schedule** — Epochs 0–2 used hard clips, epochs 3–5 added medium clips, and epoch 6 onward used all training clips.
- **Output** — `/home/experiments/hard_first/pred_finetune/version_1`. The run recorded 29 validation epochs (0–28). The final epoch is consistent with early stopping after 20 epochs without a new best SI-SDR.
- **Best checkpoint** — Epoch 8 reached **12.975 dB SI-SDR**, **1.853 PESQ**, and **0.713 ESTOI**. Peak SI-SDR was about 0.18 dB below the baseline and 0.06 dB below easy-first.

| Epoch | 0 | 2 | 3 (medium added) | 5 | 6 (all clips) | 8 (best) | 20 | 28 (last) |
|---|---|---|---|---|---|---|---|---|
| Hard first SI-SDR (dB) | 12.878 | 12.819 | 12.898 | 12.937 | 12.912 | 12.975 | 12.802 | 12.699 |

---

## Per-condition evaluation (val set), 30 Nov

Made with `evaluate.py` (best `-EMA` checkpoint of each run). Full output on GNoto: `/home/eval_val.txt`, per clip: `/home/eval_val.csv`.
Hard-first output on GNoto is in `/home/eval_hard_first_val.txt`, with per-clip scores in `/home/eval_hard_first_val.csv`.
Check: the "all" row matches the training logs exactly (baseline 13.152, easy_first 13.036, hard_first 12.975), so the script loads the right models.
Reminder: these are val scores and the best epoch was chosen on val, so they are slightly optimistic. Test set = final report only.

**SI-SDR (dB)**

| Clips | n | Noisy | Pretrained | Baseline | Easy first | Hard first |
|---|---|---|---|---|---|---|
| **All** | 178 | 3.63 | 11.47 | **13.15** | 13.04 | 12.975 |
| Easy (≥7 dB) | 55 | 10.62 | 16.46 | **18.22** | 18.09 | 18.141 |
| Medium (0–7 dB) | 66 | 3.48 | 11.92 | **13.36** | 13.26 | 13.205 |
| Hard (<0 dB) | 57 | −2.96 | 6.13 | **8.02** | 7.90 | 7.724 |
| BUS | 44 | 3.91 | 13.45 | **15.23** | 15.15 | 15.206 |
| CAF | 46 | 3.99 | 11.79 | **13.26** | 13.06 | 13.012 |
| PED | 50 | 3.41 | 10.26 | **11.78** | 11.68 | 11.573 |
| STR | 38 | 3.15 | 10.38 | **12.42** | 12.35 | 12.190 |

**PESQ**

| Clips | Noisy | Pretrained | Baseline | Easy first | Hard first |
|---|---|---|---|---|---|
| **All** | 1.16 | 1.71 | **1.87** | 1.86 | 1.853 |
| Easy | 1.33 | 2.19 | **2.41** | 2.40 | 2.424 |
| Medium | 1.10 | 1.68 | **1.83** | 1.82 | 1.806 |
| Hard | 1.06 | 1.28 | **1.39** | 1.37 | 1.357 |
| BUS / CAF / PED / STR | 1.25 / 1.11 / 1.13 / 1.13 | 1.94 / 1.66 / 1.55 / 1.73 | 2.15 / 1.77 / 1.72 / 1.86 | 2.14 / 1.75 / 1.69 / 1.87 | 2.127 / 1.751 / 1.709 / 1.849 |

**ESTOI**

| Clips | Noisy | Pretrained | Baseline | Easy first | Hard first |
|---|---|---|---|---|---|
| **All** | 0.511 | 0.688 | **0.716** | 0.714 | 0.713 |
| Easy | 0.716 | 0.849 | **0.868** | 0.865 | 0.865 |
| Medium | 0.506 | 0.717 | **0.740** | 0.736 | 0.735 |
| Hard | 0.319 | 0.500 | 0.543 | 0.543 | 0.541 |
| BUS / CAF / PED / STR | 0.641 / 0.475 / 0.428 / 0.515 | 0.786 / 0.673 / 0.620 / 0.685 | 0.802 / 0.703 / 0.650 / 0.719 | 0.801 / 0.695 / 0.652 / 0.719 | 0.801 / 0.696 / 0.649 / 0.715 |

**What it says**
- **Fine-tuning helps everywhere** (pretrained → baseline): about +1.4 to +2.0 dB on every level and every noise type. Biggest gain on hard clips (+1.9 dB) and street noise (+2.0 dB).
- **Easy-first is slightly below the baseline on every group** (−0.07 to −0.20 dB SI-SDR). It is not "better on easy, worse on hard": it's uniformly a little worse. ESTOI is basically tied (hard: 0.543 both).
- **The model improves hard clips the most in absolute terms** (+11 dB SI-SDR vs +7.6 dB on easy clips), but hard clips stay far behind after cleaning (8.0 vs 18.2 dB).
- **Noise type, after cleaning:** BUS easiest (15.2 dB), then CAF (13.3), STR (12.4), **PED hardest** (11.8 dB, ESTOI 0.650). Before cleaning, café has the 2nd-lowest ESTOI; Alina's "café is hard" holds for intelligibility of the noisy input, but after enhancement pedestrian noise is the hardest.
- **Hard-first** had lower SI-SDR than the baseline in every group. On hard clips it reached 7.724 dB, about 0.30 dB below the baseline and 0.18 dB below easy-first. Its easy-clip PESQ was slightly higher than both at 2.424.
- **Caveat** — Each setting has one run on 178 validation clips, so a 0.1 dB gap could be due to chance.


### 4. Model Curriculum (Model CL), 30 Nov

- **Objective:** progressively increase the number of active residual blocks in the NCSN++ network during training, instead of using all residual blocks from the beginning.
- **Implementation:** implemented externally through a custom forward pass and a PyTorch Lightning callback, without modifying the installed NeMo source code.
- **Settings:** fine-tune `predictive.nemo`, `BATCH=1`, `EPOCHS=30`, starting with 1 active residual block per resolution.
- **Schedule:** progressively activate one additional residual block every 10 epochs:
  - Epochs 0–9: 1/3 active blocks.
  - Epochs 10–19: 2/3 active blocks.
  - Epochs 20–29: 3/3 active blocks.
- **DDP:** enabled `find_unused_parameters=True` to handle parameters belonging to inactive blocks during the early stages.
- **Folder / log:** `/home/experiments/model_curriculum_30epochs`, training log from the Model CL run.
- **Ran:** 30 epochs (all completed) from 17:42 until 19:05.

**Result:** best SI-SDR **12.77 dB at epoch 21** (PESQ 1.83, ESTOI 0.705).

| Epoch | 0 | 9 | 10 (2 blocks) | 19 | 20 (3 blocks) | 21 (best) | 29 (last) |
|---|---|---|---|---|---|---|---|
| SI-SDR | 9.47 | 11.66 | 12.05 | 12.48 | 12.76 | **12.77** | 12.63 |

**Takeaway:**
- Validation SI-SDR increases progressively throughout training.
- Clear improvements occur when additional residual blocks are activated: from 11.66 dB at epoch 9 to 12.05 dB at epoch 10, and from 12.48 dB at epoch 19 to 12.76 dB at epoch 20.
- The best result is reached at epoch 21, followed by a small decline towards the end of training.
- Compared with the baseline (13.15 dB at epoch 3), Model CL is **0.38 dB lower** in best SI-SDR. It also has lower PESQ (1.83 vs. 1.87) and ESTOI (0.705 vs. 0.716).

**Interpretation:** Model CL learns progressively as more of the network becomes active, but with this schedule it does not outperform standard fine-tuning. The baseline reaches its best result much earlier, whereas Model CL needs around 20 epochs to reach its peak.


## Per-condition evaluation (val set), 30 Nov

Made with `evaluate.py`, using the best `-EMA` checkpoint of each run. For Model CL, the selected checkpoint was:

`/home/experiments/model_curriculum_30epochs/pred_finetune/checkpoints/pred_finetune--val_sisdr=12.7732-epoch=21-EMA.ckpt`

Full Model CL output on GNoto: `/home/model_curriculum_eval.csv`.

The overall SI-SDR (12.773 dB) matches the best validation score reported by `show_results.py` at epoch 21, confirming that the correct checkpoint was loaded.

Reminder: these are validation scores, and the best epoch was selected using the validation set, so the results are slightly optimistic. The test set should be reserved for the final report.

**SI-SDR (dB)**

| Clips | n | Noisy | Model CL |
|---|---|---|---|
| **All** | 178 | 3.63 | **12.77** |
| Easy (≥7 dB) | 55 | 10.62 | 17.94 |
| Medium (0–7 dB) | 66 | 3.48 | 13.04 |
| Hard (<0 dB) | 57 | −2.96 | 7.48 |
| BUS | 44 | 3.91 | 14.70 |
| CAF | 46 | 3.99 | 12.93 |
| PED | 50 | 3.41 | 11.40 |
| STR | 38 | 3.15 | 12.15 |

**PESQ**

| Clips | Noisy | Model CL |
|---|---|---|
| **All** | 1.16 | **1.83** |
| Easy | 1.33 | 2.38 |
| Medium | 1.10 | 1.80 |
| Hard | 1.06 | 1.33 |
| BUS / CAF / PED / STR | 1.25 / 1.11 / 1.13 / 1.13 | 2.09 / 1.72 / 1.69 / 1.84 |

**ESTOI**

| Clips | Noisy | Model CL |
|---|---|---|
| **All** | 0.511 | **0.705** |
| Easy | 0.716 | 0.859 |
| Medium | 0.506 | 0.725 |
| Hard | 0.319 | 0.533 |
| BUS / CAF / PED / STR | 0.641 / 0.475 / 0.428 / 0.515 | 0.795 / 0.684 / 0.636 / 0.718 |

**What it says**

- **Model CL improves the noisy input substantially:** overall SI-SDR increases from 3.63 to 12.77 dB (+9.15 dB), PESQ from 1.16 to 1.83, and ESTOI from 0.511 to 0.705.
- **Easy clips are the best-performing group after enhancement:** 17.94 dB SI-SDR and 0.859 ESTOI.
- **Hard clips remain the most difficult:** SI-SDR reaches 7.48 dB and ESTOI 0.533, despite a large improvement over the noisy input.
- **Noise type:** BUS is easiest after enhancement (14.70 dB SI-SDR), followed by CAF (12.93), STR (12.15), and PED (11.40), which remains the hardest.
- **Comparison with baseline:** Model CL reaches 12.77 dB overall SI-SDR, compared with 13.15 dB for the baseline (−0.38 dB). PESQ is also slightly lower (1.83 vs. 1.87), and ESTOI is 0.705 vs. 0.716.
- **Comparison with Easy First:** Model CL is also slightly below Easy First in overall SI-SDR (12.77 vs. 13.04 dB), although the difference is small.

**Takeaway:** Model CL successfully improves speech quality and intelligibility compared with the pretrained model's noisy input. However, progressive activation of residual blocks does not outperform standard fine-tuning in this experiment. The baseline remains the strongest overall configuration.

**Caveat:** only one run was performed for each configuration, so small differences may be due to random variation. A second seed and a Hard-first experiment would help determine whether the observed differences are consistent.


## Runs on SCITAS Kuma (L40S), 4 Dec

All runs below used one L40S GPU on Kuma, batch 1, about 1.5 min per epoch (GNoto: 4.4 min). Launched with `scitas/train_kuma.sbatch` (usage in its header). Folders on Kuma: `~/experiments/<run>`, logs: `NeMoSimplified/slurm_logs/<run>-<jobid>.out`. Per-epoch table: `python show_results.py ~/experiments/<run>`.

### 5. Baseline, lr 1e-5 (fine-tune), 4 Dec
- **Settings:** same as run 1, but `LR=1e-5`. Alina said the 1e-4 in `predictive.yaml` is her from-scratch rate, probably too high for fine-tuning. Patience 20.
- **Folder:** `~/experiments/ft_baseline_lr1e-5` (job 5199214). Early stop after epoch 24, 38 min.
- **Result:** best SI-SDR **13.263 dB at epoch 4** (PESQ 1.891, ESTOI 0.721).

| Epoch | 0 | 2 | 4 (best) | 10 | 24 (last) |
|---|---|---|---|---|---|
| SI-SDR | 12.92 | 13.21 | 13.26 | 13.16 | 12.80 |

### 6. Easy first, lr 1e-5 (fine-tune), 4 Dec
- **Settings:** same as run 2 (`easy_first`, 3 epochs per stage), but `LR=1e-5`. Patience 20.
- **Folder:** `~/experiments/ft_easy_first_lr1e-5` (job 5199215). Early stop after epoch 26, 40 min.
- **Result:** best SI-SDR **13.286 dB at epoch 6** (PESQ 1.911, ESTOI 0.723).

| Epoch | 0 | 2 (easy only) | 3 (medium in) | 6 (all in, best) | 10 | 26 (last) |
|---|---|---|---|---|---|---|
| SI-SDR | 12.77 | 12.97 | 13.18 | 13.29 | 13.23 | 12.79 |

**Takeaway (runs 5 and 6):** the lower learning rate helps both. The baseline gains 0.11 dB (13.15 to 13.26) and easy first gains 0.25 dB (13.04 to 13.29). Easy first now ends 0.02 dB above the baseline instead of 0.11 dB below it. With one run on 178 clips, that is a tie, not a win. Overfitting also comes later: at lr 1e-4 the baseline had dropped to 12.96 by epoch 10, at lr 1e-5 it still has 13.16 there.

### 7. From scratch, baseline, 4 Dec
- **Settings:** `init_from_nemo_model=null` (no pretrained weights), lr 1e-4, up to 1000 epochs, patience 100.
- **Folder:** `~/experiments/scratch_baseline` (job 5199212). Early stop after epoch 134, 3 h 23 min.
- **Result:** best SI-SDR **11.611 dB at epoch 34** (PESQ 1.657, ESTOI 0.661).

| Epoch | 0 | 5 | 10 | 20 | 34 (best) | 56 |
|---|---|---|---|---|---|---|
| SI-SDR | 4.32 | 9.82 | 10.81 | 11.44 | 11.61 | 11.44 |

**Takeaway:** it learns quickly, then stops at about the level of the pretrained model used as is (11.47), and 1.65 dB below fine-tuning (13.26). With only 0.8 h of training audio, the WSJ0 pretraining is worth a lot.

### 8. From scratch, easy first, 100 epochs per stage, 4 Dec
- **Settings:** same as run 7, plus `CURRICULUM=easy_first STAGE_EPOCHS=100`: epochs 0-99 easy, 100-199 easy + medium, 200 onward all clips.
- **Folder:** `~/experiments/scratch_easy_first` (job 5199213).
- **Result:** early stop after epoch 301 (7 h 51 min). Best SI-SDR **11.150 dB at epoch 201** (PESQ 1.656, ESTOI 0.654). Last epoch: 10.87.

| Epoch | 0 | 19 | 99 | 100 (medium in) | 199 | 200 (all in) | 201 (best) |
|---|---|---|---|---|---|---|---|
| SI-SDR | 3.08 | 9.54 | 9.15 | 10.92 | 10.64 | 11.14 | 11.15 |

**Takeaway:** every stage plateaus within about 20 epochs and then stays flat or drifts down (the easy-only stage peaked at 9.65 at epoch 17). So most of each 100-epoch stage is wasted, and the run is 0.46 dB below the scratch baseline.

### 9. From scratch, easy first, 20 epochs per stage, 4-5 Dec
- **Settings:** same as run 8, but `STAGE_EPOCHS=20`: epochs 0-19 easy, 20-39 easy + medium, 40 onward all clips.
- **Folder:** `~/experiments/scratch_easy_first_s20` (job 5202853). Early stop after epoch 141, 3 h 32 min.
- **Result:** best SI-SDR **11.569 dB at epoch 41** (PESQ 1.667, ESTOI 0.662).

| Epoch | 0 | 19 | 20 (medium in) | 39 | 40 (all in) | 41 (best) | 60 | 141 (last) |
|---|---|---|---|---|---|---|---|---|
| SI-SDR | 5.31 | 9.43 | 10.92 | 11.01 | 11.52 | 11.57 | 11.30 | 11.12 |

**Takeaway (runs 7 to 9):** shorter stages fix most of the damage: 11.57 dB with 20 epochs per stage against 11.15 dB with 100. Each new stage gives a jump right away (+1.5 dB when medium clips come in, +0.5 dB when hard clips come in). Still, the curriculum ends 0.04 dB below the scratch baseline (11.61), so from scratch it doesn't help either, it just takes longer.

### 10 to 13. Learning-rate sweep for fine-tuning, 5 Dec
Same setup as runs 5 and 6 (fine-tune `predictive.nemo`, 30 epochs, patience 20, easy first with 3 epochs per stage), only the learning rate changes. Folders: `~/experiments/ft_<baseline|easy_first>_lr<rate>` (jobs 5203085 to 5203088).

Best val SI-SDR per learning rate (best epoch in brackets):

| lr | Baseline | Easy first | Easy first minus baseline |
|---|---|---|---|
| 1e-4 (runs 1, 2) | 13.15 (3) | 13.04 (10) | -0.11 |
| 3e-5 (runs 12, 13) | **13.29** (4) | 13.22 (4) | -0.07 |
| 1e-5 (runs 5, 6) | 13.26 (4) | **13.29** (6) | +0.03 |
| 3e-6 (runs 10, 11) | 13.23 (10) | 13.25 (11) | +0.02 |

Curves (val SI-SDR):

| Run | ep 0 | ep 2 | ep 4 | ep 10 | last |
|---|---|---|---|---|---|
| 10. Baseline, 3e-6 | 12.64 | 13.05 | – | 13.23 (best) | 13.02 (ep 29) |
| 11. Easy first, 3e-6 | 12.52 | 12.86 | – | 13.25 (ep 11, best) | 13.05 (ep 29) |
| 12. Baseline, 3e-5 | 13.08 | 13.28 | 13.29 (best) | 13.12 | 12.75 (ep 24) |
| 13. Easy first, 3e-5 | 12.94 | 12.91 | 13.22 (best) | 13.12 | 12.74 (ep 24) |

**Takeaway:** from 3e-6 to 3e-5 the best score barely moves (13.22 to 13.29 dB). Only 1e-4 is clearly worse. A smaller rate mostly shifts the peak later (epoch 10 to 11 at 3e-6 against epoch 4 at 3e-5) and slows the overfitting after it. Easy first against baseline goes from -0.07 to +0.03 dB depending on the rate, with no consistent sign, so with one run each it is a tie. We keep 1e-5 as the default fine-tuning rate.

### 14 to 17. Repeat runs with seeds (baseline and easy first, lr 1e-5), 5 Dec
- **Why:** every result above is one run, so we couldn't tell whether gaps of a few hundredths of a dB are real or chance.
- **Settings:** same as runs 5 and 6 (fine-tune, lr 1e-5, 30 epochs, patience 20, easy first with 3 epochs per stage), plus `SEED=1` or `SEED=2`. `SEED` fixes the training randomness (weight init, shuffle order, random 2 s crops) and the curriculum's clip order (added in `972d068`).
- **Folders:** `~/experiments/ft_<baseline|easy_first>_lr1e-5_s<1|2>` (jobs 5210088 to 5210091). All 4 ran at the same time, 44 to 49 min each.
- Runs 5 and 6 (no seed) count as the third run of each setting.

| Seed | Baseline SI-SDR (best epoch) | Easy first SI-SDR (best epoch) |
|---|---|---|
| none (runs 5, 6) | 13.263 (4) | 13.286 (6) |
| 1 (runs 14, 15) | 13.262 (4) | 13.271 (7) |
| 2 (runs 16, 17) | 13.258 (5) | 13.274 (7) |
| **Mean ± std (n = 3)** | **13.261 ± 0.003** | **13.277 ± 0.008** |

| Metric | Baseline | Easy first |
|---|---|---|
| SI-SDR (dB) | 13.261 ± 0.003 | 13.277 ± 0.008 |
| PESQ | 1.889 ± 0.002 | 1.905 ± 0.008 |
| ESTOI | 0.721 ± 0.000 | 0.723 ± 0.001 |

**Takeaway:**
- Runs are very repeatable: the 3 baseline runs fall within 0.005 dB of each other, easy first within 0.015 dB.
- At lr 1e-5, all 3 easy-first runs beat all 3 baseline runs: +0.016 dB SI-SDR and +0.016 PESQ on average. Welch t-test on SI-SDR: p = 0.06 (n = 3 each), so borderline.
- The gain is consistent but very small, far below what a listener would notice.
- Easy first peaks later (epoch 6 to 7 against 4 to 5), right after the last level comes in at epoch 6.
- The seeds only vary the training. All runs are scored on the same 178 validation clips, so this spread doesn't include the uncertainty from which clips are in the validation set.

### Per-condition evaluation of the seed runs (val set, lr 1e-5), 5 Dec
Made with `evaluate.py` on the best `-EMA` checkpoint of each of the 6 runs (3 baseline, 3 easy first). Values are the mean over the 3 seeds. Output on Kuma: `~/experiments/eval_val_lr1e-5_seeds.txt` (per-seed tables) and `.csv` (per clip). The overall numbers match `show_results.py`, so the right checkpoints were loaded.

| Clips | n | Noisy SI-SDR | Baseline SI-SDR | Easy first SI-SDR | Diff | Easy first wins all 3 seeds? | Diff PESQ |
|---|---|---|---|---|---|---|---|
| **All** | 178 | 3.63 | 13.261 | 13.277 | **+0.016** | yes | +0.016 |
| Easy (≥7 dB) | 55 | 10.62 | 18.302 | 18.313 | +0.010 | no | +0.015 |
| Medium (0-7 dB) | 66 | 3.48 | 13.471 | 13.485 | +0.013 | yes | +0.020 |
| Hard (<0 dB) | 57 | -2.96 | 8.153 | 8.177 | +0.024 | no | +0.010 |
| BUS | 44 | 3.91 | 15.374 | 15.371 | -0.003 | no | +0.010 |
| CAF | 46 | 3.99 | 13.343 | 13.324 | -0.018 | no | +0.021 |
| PED | 50 | 3.41 | 11.958 | 11.948 | -0.010 | no | +0.016 |
| STR | 38 | 3.15 | 12.431 | 12.543 | **+0.112** | yes | +0.016 |

ESTOI is tied everywhere (differences ≤ 0.002) except street noise (0.722 against 0.730).

**What it says:**
- **The SI-SDR gain comes from street noise.** Easy first is +0.11 dB on STR clips, consistent over all 3 seeds, and about zero (-0.02 to 0.00) on the other 3 noise types. Street clips alone account for the whole overall +0.016 dB.
- **By difficulty level** the gain is small everywhere (+0.01 to +0.02 dB), slightly larger on hard clips, but not consistent across seeds there.
- **PESQ** is a bit higher with easy first in every group (+0.01 to +0.02), so the perceived-quality gain is broader than the SI-SDR one.
- Why street noise: not known yet. A guess to check: street noise is more varied (traffic, horns), and seeing clean-ish versions of it first may help. Next would be crossing noise type with difficulty level.
- Caveat: 38 street clips, one validation set. The test set will tell whether this holds.

### 18 to 21. Repeat runs with seeds at lr 3e-5, 5 Dec
- **Why:** at lr 3e-5 the single runs (12, 13) had easy first 0.07 dB below the baseline, the opposite of lr 1e-5. Is that real?
- **Settings:** same as runs 12 and 13, plus `SEED=1` or `SEED=2`. Folders `~/experiments/ft_<baseline|easy_first>_lr3e-5_s<1|2>` (jobs 5210265 to 5210268), 37 to 43 min each.

| Seed | Baseline SI-SDR (best epoch) | Easy first SI-SDR (best epoch) |
|---|---|---|
| none (runs 12, 13) | 13.286 (4) | 13.217 (4) |
| 1 (runs 18, 19) | 13.298 (3) | 13.231 (7) |
| 2 (runs 20, 21) | 13.280 (3) | 13.229 (4) |
| **Mean ± std (n = 3)** | **13.288 ± 0.009** | **13.226 ± 0.008** |

PESQ 1.898 ± 0.009 against 1.882 ± 0.004, ESTOI 0.723 against 0.721.

**Takeaway:**
- At lr 3e-5, all 3 baseline runs beat all 3 easy-first runs: **-0.062 dB** for easy first, Welch t-test p = 0.001. This one is clearly real.
- At lr 1e-5 it was the other way round, +0.016 dB for easy first (p = 0.06).
- So the effect of the curriculum depends on the learning rate: a tiny gain at lr 1e-5, a clear loss at lr 3e-5. A guess to check: at the higher rate, the 3 easy-only epochs push the pretrained model further toward easy clips, and it doesn't fully recover.
- Best overall is a tie: baseline at lr 3e-5 (13.288) and easy first at lr 1e-5 (13.277) are 0.011 dB apart.

### 22 to 23. Hard-first fine-tuning at lr 1e-5, 6 Dec

- **Settings** — Fine-tuned `predictive.nemo` with batch size 1, three epochs per curriculum stage, a 30-epoch cap, and early-stopping patience of 20. Both runs logged 28 validation epochs (0–27), consistent with early stopping after epoch 7.
- **Folders on Kuma** — `~/experiments/ft_hard_first_lr1e-5_s1_20261206_125006` and `~/experiments/ft_hard_first_lr1e-5_s2_20261206_125006`.

| Seed | Baseline SI-SDR (dB) | Easy-first SI-SDR (dB) | Hard-first SI-SDR (dB) | Hard-first best epoch | Hard-first PESQ | Hard-first ESTOI |
|---|---|---|---|---|---|---|
| 1 | 13.262 | 13.271 | 13.142 | 7 | 1.863 | 0.717 |
| 2 | 13.258 | 13.274 | 13.152 | 7 | 1.866 | 0.717 |

Across the two matched seeds, hard first averaged **13.147 dB**, trailing baseline by **0.113 dB** and easy first by **0.126 dB** on validation SI-SDR. Both comparisons favored the other method on each seed.

### 24 to 25. Hard-first fine-tuning at lr 3e-5, 6 Dec

- **Settings** — Same as runs 22 and 23, with lr 3e-5. Seeds 1 and 2 logged 25 and 24 validation epochs, respectively, consistent with early stopping at patience 20.
- **Folders on Kuma** — `~/experiments/ft_hard_first_lr3e-5_s1_20261206_154334` and `~/experiments/ft_hard_first_lr3e-5_s2_20261206_154334`.

| Seed | Baseline SI-SDR (dB) | Easy-first SI-SDR (dB) | Hard-first SI-SDR (dB) | Hard-first best epoch | Hard-first PESQ | Hard-first ESTOI |
|---|---|---|---|---|---|---|
| 1 | 13.298 | 13.231 | 13.110 | 4 | 1.842 | 0.717 |
| 2 | 13.280 | 13.229 | 13.113 | 3 | 1.838 | 0.716 |

Across the two matched seeds, hard first averaged **13.112 dB**, about **0.178 dB** below the baseline and **0.119 dB** below easy first.

### 26. From scratch, hard first, 20 epochs per stage, 6–7 Dec

- **Settings** — Same as run 9 (lr 1e-4, batch size 1, up to 1,000 epochs, patience 100), with hard clips at epochs 0–19, hard and medium clips at epochs 20–39, and all clips from epoch 40.
- **Folder on Kuma** — `~/experiments/scratch_hard_first_lr1e-4_s20_20261206_155106`.
- **Result** — Best validation SI-SDR was **11.333 dB at epoch 44** (PESQ 1.640, ESTOI 0.658). The run logged 145 validation epochs, consistent with early stopping at patience 100.

Hard first scored **0.236 dB below** the 20-epoch easy-first schedule in run 9 (11.569 dB at epoch 41) and **0.278 dB below** the scratch baseline in run 7 (11.611 dB at epoch 34). Each configuration has one run.



### 27 to 29. From scratch, model curriculum, learning-rate sweep (lr 1e-5, 1e-4, 1e-6), 7 Dec

- **Settings:** train from scratch (`scratch`, no pretrained weights) with `MODEL_CURRICULUM=1`, `EPOCHS=500`, `PATIENCE=150`, `STAGE_EPOCHS=50`. Only the learning rate changes between runs.
- **Folders on Kuma:** `/scratch/mariesen/cs433-project/experiments/model_cl_run1_lr1e-5`, `model_cl_run2_lr1e-4` and `model_cl_run3_lr1e-6`.
- **Per-clip scores:** `/scratch/mariesen/cs433-project/experiments/model_cl_eval_val_set.csv`
- Evaluated on the validation set (178 clips) with `evaluate.py`, using the best `-EMA` checkpoint of each run.

| Run | Learning rate | Best epoch | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---|---|---|---|---|
| 27. From scratch, model CL | 1e-5 | 48 | 11.40 | 1.65 | 0.647 | +7.78 | +0.49 | +0.135 |
| 28. From scratch, model CL | 1e-4 | 43 | **11.63** | **1.66** | **0.659** | +8.00 | +0.50 | +0.147 |
| 29. From scratch, model CL | 1e-6 | 265 | 10.42 | 1.60 | 0.630 | +6.79 | +0.45 | +0.119 |

The overall SI-SDR of runs 27 and 28 matches the best val score in the checkpoint file names (11.4002 and 11.6253), so the right checkpoints were loaded.

**Per-condition evaluation (val set)**

**SI-SDR (dB)**

| Clips | n | Noisy | Run 27 (1e-5) | Run 28 (1e-4) | Run 29 (1e-6) |
|---|---|---|---|---|---|
| **All** | 178 | 3.625 | 11.400 | **11.625** | 10.415 |
| Easy (≥7 dB) | 55 | 10.615 | 16.692 | **16.914** | 15.620 |
| Medium (0–7 dB) | 66 | 3.482 | 11.783 | **11.990** | 10.850 |
| Hard (<0 dB) | 57 | -2.956 | 5.851 | **6.100** | 4.890 |
| BUS | 44 | 3.909 | 13.327 | **13.555** | 12.420 |
| CAF | 46 | 3.986 | 11.325 | **11.628** | 10.294 |
| PED | 50 | 3.405 | 9.945 | **10.151** | 8.953 |
| STR | 38 | 3.146 | 11.175 | **11.327** | 10.166 |

**PESQ**

| Clips | n | Noisy | Run 27 (1e-5) | Run 28 (1e-4) | Run 29 (1e-6) |
|---|---|---|---|---|---|
| **All** | 178 | 1.156 | 1.647 | **1.658** | 1.603 |
| Easy (≥7 dB) | 55 | 1.327 | 2.107 | **2.117** | 2.029 |
| Medium (0–7 dB) | 66 | 1.100 | 1.612 | **1.628** | 1.570 |
| Hard (<0 dB) | 57 | 1.055 | 1.244 | **1.252** | 1.230 |
| BUS | 44 | 1.250 | 1.871 | **1.893** | 1.780 |
| CAF | 46 | 1.112 | **1.528** | 1.525 | 1.498 |
| PED | 50 | 1.129 | 1.529 | **1.531** | 1.502 |
| STR | 38 | 1.134 | 1.686 | **1.715** | 1.657 |

**ESTOI**

| Clips | n | Noisy | Run 27 (1e-5) | Run 28 (1e-4) | Run 29 (1e-6) |
|---|---|---|---|---|---|
| **All** | 178 | 0.511 | 0.647 | **0.659** | 0.630 |
| Easy (≥7 dB) | 55 | 0.716 | 0.818 | **0.824** | 0.805 |
| Medium (0–7 dB) | 66 | 0.506 | 0.668 | **0.680** | 0.656 |
| Hard (<0 dB) | 57 | 0.319 | 0.456 | **0.474** | 0.431 |
| BUS | 44 | 0.641 | 0.752 | **0.757** | 0.731 |
| CAF | 46 | 0.475 | 0.613 | **0.636** | 0.596 |
| PED | 50 | 0.428 | 0.571 | **0.583** | 0.557 |
| STR | 38 | 0.515 | 0.665 | **0.671** | 0.651 |

**Takeaway:**
- lr 1e-4 is best on almost every group and metric. The only exception is CAF PESQ (1.525 against 1.528 at 1e-5). lr 1e-6 is lowest everywhere, about 1.2 dB below lr 1e-4 in overall SI-SDR.
- The gap between 1e-4 and 1e-5 is small (+0.22 dB overall) and the gap to 1e-6 is large (+1.21 dB) probably because lr=1e-6 is too small and don't have time to converge to an optimum .
- All three runs stay below fine-tuning (about 13.3 dB). The best one (11.63 dB) is level with the from-scratch baseline (run 7, 11.61 dB) and the from-scratch easy-first run 9 (11.57 dB).
- Caveat: one run per learning rate on 178 validation clips, so gaps of a few hundredths of a dB are not meaningful.
---


### 30 to 33. From scratch, model curriculum, stage length and learning rate, 8 Dec

- **Settings:** train from scratch (`scratch`, no pretrained weights) with `MODEL_CURRICULUM=1`, `EPOCHS=500`, `PATIENCE=100`. Runs 30 to 32 use `STAGE_EPOCHS=10` and only change the learning rate. Run 33 uses `STAGE_EPOCHS=20`.
- **Folders on Kuma:** `/scratch/mariesen/cs433-project/experiments/model_cl_run4_lr1e-4`, `model_cl_run5_lr1e-5_st10`, `model_cl_run6_lr5e-6_st10` and `model_cl_run7_lr3e-5_st20`. These are the names used when launching, so they are numbered 4 to 7 on Kuma and 30 to 33 here.
- **Per-clip scores:** `/scratch/mariesen/cs433-project/experiments/model_cl_eval_val_runs4to7.csv`
- Evaluated on the validation set (178 clips) with `evaluate.py`, using the best `-EMA` checkpoint of each run.

| Run | Learning rate | Epochs per stage | Best epoch | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---|---|---|---|---|---|
| 30. From scratch, model CL | 1e-4 | 10 | 44 | **11.62** | 1.67 | **0.658** | +7.99 | +0.51 | +0.147 |
| 31. From scratch, model CL | 1e-5 | 10 | 155 | 10.65 | 1.62 | 0.642 | +7.02 | +0.46 | +0.131 |
| 32. From scratch, model CL | 5e-6 | 10 | 107 | 10.93 | 1.66 | 0.646 | +7.31 | +0.50 | +0.135 |
| 33. From scratch, model CL | 3e-5 | 20 | 39 | 11.53 | **1.67** | 0.656 | +7.91 | +0.52 | +0.145 |

Δ = run minus noisy input (3.625 dB, 1.156, 0.511). All four runs ended by early stopping (patience 100) after epochs 145, 256, 208 and 140. The overall SI-SDR matches the best val score in the checkpoint file names (11.6210, 10.6490, 10.9318, 11.5327), so the right checkpoints were loaded.

**Per-condition evaluation (val set)**

**SI-SDR (dB)**

| Clips | n | Noisy | Run 30 (1e-4, st 10) | Run 31 (1e-5, st 10) | Run 32 (5e-6, st 10) | Run 33 (3e-5, st 20) |
|---|---|---|---|---|---|---|
| **All** | 178 | 3.625 | **11.621** | 10.649 | 10.932 | 11.533 |
| Easy (≥7 dB) | 55 | 10.615 | **16.955** | 15.621 | 16.115 | 16.829 |
| Medium (0–7 dB) | 66 | 3.482 | **11.960** | 11.121 | 11.348 | 11.858 |
| Hard (<0 dB) | 57 | -2.956 | **6.082** | 5.306 | 5.448 | 6.045 |
| BUS | 44 | 3.909 | **13.597** | 12.461 | 13.028 | 13.449 |
| CAF | 46 | 3.986 | **11.537** | 10.637 | 10.762 | 11.450 |
| PED | 50 | 3.405 | **10.185** | 9.297 | 9.441 | 10.104 |
| STR | 38 | 3.146 | **11.324** | 10.345 | 10.671 | 11.293 |

**PESQ**

| Clips | n | Noisy | Run 30 (1e-4, st 10) | Run 31 (1e-5, st 10) | Run 32 (5e-6, st 10) | Run 33 (3e-5, st 20) |
|---|---|---|---|---|---|---|
| **All** | 178 | 1.156 | 1.670 | 1.617 | 1.659 | **1.673** |
| Easy (≥7 dB) | 55 | 1.327 | 2.144 | 2.036 | 2.115 | **2.150** |
| Medium (0–7 dB) | 66 | 1.100 | 1.627 | 1.583 | 1.620 | **1.636** |
| Hard (<0 dB) | 57 | 1.055 | 1.263 | 1.252 | **1.264** | 1.255 |
| BUS | 44 | 1.250 | **1.911** | 1.781 | 1.889 | 1.903 |
| CAF | 46 | 1.112 | 1.533 | 1.517 | 1.549 | **1.552** |
| PED | 50 | 1.129 | 1.542 | 1.540 | 1.528 | **1.551** |
| STR | 38 | 1.134 | **1.726** | 1.650 | 1.698 | 1.713 |

**ESTOI**

| Clips | n | Noisy | Run 30 (1e-4, st 10) | Run 31 (1e-5, st 10) | Run 32 (5e-6, st 10) | Run 33 (3e-5, st 20) |
|---|---|---|---|---|---|---|
| **All** | 178 | 0.511 | **0.658** | 0.642 | 0.646 | 0.656 |
| Easy (≥7 dB) | 55 | 0.716 | **0.826** | 0.810 | 0.815 | 0.825 |
| Medium (0–7 dB) | 66 | 0.506 | **0.679** | 0.665 | 0.665 | 0.677 |
| Hard (<0 dB) | 57 | 0.319 | **0.471** | 0.454 | 0.460 | 0.470 |
| BUS | 44 | 0.641 | 0.757 | 0.742 | 0.749 | **0.758** |
| CAF | 46 | 0.475 | **0.632** | 0.619 | 0.613 | 0.630 |
| PED | 50 | 0.428 | **0.584** | 0.567 | 0.577 | 0.577 |
| STR | 38 | 0.515 | 0.672 | 0.654 | 0.657 | **0.674** |

**Takeaway:**
- lr 1e-4 with 10 epochs per stage (run 30) is best on SI-SDR in every group. Run 33 (lr 3e-5, 20 epochs per stage) is 0.09 dB behind on SI-SDR, has the best overall PESQ (1.673) and is tied on ESTOI (0.656 against 0.658). Those two are a tie.
- Stage length made no difference at lr 1e-4: 11.621 dB with 10 epochs per stage (run 30) against 11.625 dB with 50 (run 28).
- At lr 1e-5, 10 epochs per stage (run 31, 10.65 dB) is 0.75 dB below 50 epochs per stage (run 27, 11.40 dB). Run 31 was not cut short: it trained until epoch 256 and peaked late, at epoch 155. Run 32 (5e-6) also peaked late, at epoch 107, and scores higher than run 31 (10.93 against 10.65 dB), which breaks the expected trend. With one run per setting, this could be seed noise, and a repeat with `SEED=1` and `SEED=2` would show it.
- Low learning rates peak much later than high ones: epoch 155 at 1e-5 and 107 at 5e-6, against epochs 39 to 44 at 3e-5 and 1e-4. They also end lower, so a small lr is not worth the GPU time here.
- No setting beats the from-scratch baseline by a clear margin: the best is 11.62 dB against 11.61 dB (run 7) and 11.63 dB (run 28). All stay about 1.7 dB below fine-tuning (about 13.3 dB).
- Caveat: one run per setting on 178 validation clips, so gaps of a few hundredths of a dB are not meaningful.

## Healthy vs pathological speakers (val set), 7 Dec

`evaluate.py` now also splits clips by the speaker's diagnosis, read from PVQD's `Demographics.xlsx` (`curriculum/speakers.py`): `N` = **healthy**, `Y` or a named disorder (MTD, atrophy, VF paralysis, …) = **pathological**, empty = **unknown** (e.g. the BL speakers). Each row also shows the mean input SNR ("SNR in"), because groups aren't equally noisy and noisier input scores lower whatever the voice.

Val: 6 healthy speakers (36 clips, SNR in 4.52 dB), 22 pathological (130 clips, 3.31 dB), 2 unknown (12 clips). Same 6 checkpoints as the 5 Dec per-condition evaluation; the overall row matches it exactly. Output on Kuma: `~karpache/experiments/eval_val_groups_dev.csv`.

SI-SDR, mean of 3 seeds for the fine-tuned models (Δ = improvement over the noisy input):

| Model | Healthy SI-SDR | Healthy Δ | Pathological SI-SDR | Pathological Δ | Gap in Δ |
|---|---|---|---|---|---|
| Noisy input | 4.52 | 0 | 3.32 | 0 | – |
| Pretrained only | 14.78 | +10.26 | 10.62 | +7.30 | 2.96 |
| Baseline, lr 1e-5 (runs 5, 14, 16) | 15.37 | +10.85 | 12.72 | +9.40 | 1.45 |
| Easy first, lr 1e-5 (runs 6, 15, 17) | 15.37 | +10.85 | 12.73 | +9.41 | 1.44 |

- The pretrained model (trained on typical voices) helps pathological voices about 3 dB less.
- Fine-tuning on PVQD gains +2.1 dB on pathological voices and +0.6 dB on healthy ones, so it halves the gap.
- The curriculum makes no difference in either group.
- Caveat: only 6 healthy speakers in val.

---

## Test set: final evaluation, 7–10 Dec

**Original evaluation, 7 Dec.** The list of models was fixed before evaluation. Learning rate, checkpoint, and stage length were selected on validation. Hard-first runs 22–26 were evaluated separately on the same test split.

- **Models:** pretrained only; baseline and easy first at lr 1e-5, 3 seeds each (runs 5/14/16 and 6/15/17); from scratch baseline (run 7) and easy first 20 ep/stage (run 9). Best `-EMA` checkpoint of each run, picked by val SI-SDR.
- **Test set:** 175 clips, 30 speakers never seen in training or validation (9 healthy / 54 clips, 19 pathological / 109 clips, 2 unknown / 12 clips). Noisy input SI-SDR 4.49 dB against 3.63 on val, so the test clips are less noisy: compare val and test on Δ, not raw scores.
- `evaluate.py` with speaker groups, Kuma job 5227251 (2.5 min). Output: `~karpache/experiments/eval_test_final.txt` (tables) and `.csv` (per clip).

**Overall**

| Model | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI | Val ΔSI-SDR |
|---|---|---|---|---|---|---|---|
| Noisy input | 4.49 | 1.22 | 0.547 | 0 | 0 | 0 | 0 |
| Pretrained only | 12.35 | 1.85 | 0.739 | +7.87 | +0.64 | +0.192 | +7.85 |
| **Baseline, lr 1e-5, mean of 3** | **14.10 ± 0.001** | 2.06 | 0.767 | +9.62 | +0.84 | +0.220 | +9.64 |
| **Easy first, lr 1e-5, mean of 3** | **14.11 ± 0.016** | 2.06 | 0.768 | +9.62 | +0.84 | +0.221 | +9.65 |
| From scratch, baseline (run 7) | 12.36 | 1.79 | 0.706 | +7.88 | +0.58 | +0.159 | +7.99 |
| From scratch, easy first (run 9) | 12.29 | 1.81 | 0.712 | +7.80 | +0.59 | +0.165 | +7.94 |
| Hard first, fine-tune, lr 1e-5, seed 1 (run 22) | — | — | — | +9.507 | +0.801 | +0.215 | +9.51 |
| Hard first, fine-tune, lr 1e-5, seed 2 (run 23) | — | — | — | +9.506 | +0.808 | +0.216 | +9.52 |
| Hard first, fine-tune, lr 3e-5, seed 1 (run 24) | — | — | — | +9.457 | +0.781 | +0.215 | +9.48 |
| Hard first, fine-tune, lr 3e-5, seed 2 (run 25) | — | — | — | +9.424 | +0.781 | +0.215 | +9.48 |
| From scratch, hard first, lr 1e-4, 20 epochs per stage (run 26) | — | — | — | +7.535 | +0.576 | +0.163 | +7.70 |

Kuma job 5263853 evaluated the best EMA checkpoint of each run, selected by validation SI-SDR, on all 175 clips in `dataset_test.json`. Per-clip scores are in `~/experiments/eval_test_hard_first_5263853.csv` on Kuma.

The hard-first output reports gains over noisy input. Dashes indicate that absolute scores were unavailable in the supplied output.

**Hard-first test SI-SDR gains by input difficulty**

| Input difficulty | Clips | Run 22 ΔSI-SDR | Run 23 ΔSI-SDR | Run 24 ΔSI-SDR | Run 25 ΔSI-SDR | Run 26 ΔSI-SDR |
|---|---:|---:|---:|---:|---:|---:|
| Easy (≥7 dB) | 72 | +7.495 | +7.497 | +7.386 | +7.326 | +5.901 |
| Medium (0 to <7 dB) | 57 | +10.831 | +10.827 | +10.814 | +10.782 | +8.922 |
| Hard (<0 dB) | 46 | +11.017 | +11.012 | +11.015 | +11.026 | +8.375 |

The scratch hard-first run gained about **0.27 dB less** than its easy-first counterpart (run 9, +7.80 dB) and about **0.35 dB less** than the scratch baseline (run 7, +7.88 dB). Each scratch configuration has one run. At lr 1e-5, the two hard-first fine-tunes averaged about +9.51 dB, compared with +9.62 dB in the existing three-run summaries for baseline and easy first. Those summaries include an additional run with the seed unset.

**Healthy vs pathological (SI-SDR)**

| Model | Healthy SI-SDR | Healthy Δ | Pathological SI-SDR | Pathological Δ | Gap in Δ |
|---|---|---|---|---|---|
| Noisy input | 4.01 | 0 | 4.51 | 0 | – |
| Pretrained only | 14.35 | +10.34 | 11.21 | +6.70 | 3.64 |
| Baseline, lr 1e-5, mean of 3 | 14.95 | +10.95 | 13.54 | +9.03 | 1.92 |
| Easy first, lr 1e-5, mean of 3 | 14.97 | +10.96 | 13.56 | +9.04 | 1.92 |
| From scratch, baseline | 13.33 | +9.33 | 11.73 | +7.22 | 2.11 |
| From scratch, easy first | 13.22 | +9.22 | 11.69 | +7.18 | 2.04 |

**Easy first minus baseline, by condition (SI-SDR, mean of 3 seeds each)**

| Clips | n | SNR in | Test diff | All 3 easy-first seeds above all 3 baseline? | Val diff (5 Dec) |
|---|---|---|---|---|---|
| All | 175 | 4.49 | +0.004 | no | +0.016 |
| Easy (≥7 dB) | 72 | 10.28 | -0.025 | no | +0.010 |
| Medium (0–7 dB) | 57 | 3.26 | -0.007 | no | +0.013 |
| Hard (<0 dB) | 46 | -2.99 | **+0.062** | yes | +0.024 |
| BUS | 43 | 4.69 | -0.036 | no | -0.003 |
| CAF | 44 | 4.15 | -0.061 | no | -0.019 |
| PED | 50 | 4.94 | +0.013 | no | -0.010 |
| STR | 38 | 4.14 | **+0.113** | yes | +0.112 |

**Takeaway:**
- **Validation was not optimistic:** test Δ matches val Δ within 0.02 dB for the fine-tuned models (+9.62 against +9.64) and within 0.15 dB from scratch. The raw test scores are higher only because the test clips are less noisy.
- **The SNR curriculum gives no overall gain on the test set:** easy first and baseline are equal (+0.004 dB SI-SDR, +0.003 PESQ). The small val edge (+0.016) does not hold.
- **The street-noise effect holds:** easy first is +0.11 dB on street clips on val and on test, with every seed. On test it is also ahead on the hardest clips (+0.06, every seed), but behind on café and bus, which cancels out overall.
- **Pathological voices are the hard case, and fine-tuning on PVQD is what helps them:** the pretrained model's healthy-pathological gap of 3.6 dB drops to 1.9 dB after fine-tuning (val: 3.0 → 1.45). On test, pathological clips start *less* noisy than healthy ones (4.51 against 4.01 dB) and still end lower, so the gap is not an SNR effect.
- **Pretraining matters:** from scratch is about 1.7 dB below fine-tuning, level with the pretrained model alone. Its gap (2.1 dB) is smaller than the pretrained model's but it is worse on both groups.
- Caveat: 175 clips and 9 healthy speakers; per-condition rows have 38 to 72 clips.

---

## Where the street-noise gain comes from (val and test), 7 Dec

Easy first beats the baseline by +0.11 dB SI-SDR on street-noise (STR) clips, on val and on test, with every seed, and by about zero elsewhere. To see why, the per-clip scores (same CSVs as above, no new runs) are split by noise type **and** difficulty level. Diff = easy first minus baseline, mean of 3 seeds each; (Y) = all 3 easy-first seeds above all 3 baseline seeds.

**Diff by noise type × level (SI-SDR, dB), n clips in brackets**

| Noise | Val easy | Val medium | Val hard | Test easy | Test medium | Test hard |
|---|---|---|---|---|---|---|
| BUS | +0.019 [16] | +0.035 [15] (Y) | -0.074 [13] | +0.054 [16] (Y) | -0.029 [18] | -0.210 [9] |
| CAF | +0.031 [15] (Y) | -0.019 [18] | -0.076 [13] | -0.107 [19] | -0.033 [11] | -0.020 [14] |
| PED | -0.029 [15] | +0.002 [20] | -0.006 [15] | -0.010 [23] | -0.003 [14] | +0.070 [13] (Y) |
| **STR** | +0.024 [9] (Y) | +0.050 [13] (Y) | **+0.213 [16] (Y)** | -0.027 [14] | +0.038 [14] (Y) | **+0.413 [10] (Y)** |

**Street clips, clip by clip**

| | Val | Test |
|---|---|---|
| Clips improved | 23 / 38 | 23 / 38 |
| Mean / median per clip | +0.112 / +0.024 | +0.113 / +0.037 |
| Share of the gain from the 3 best clips | 60 % | 85 % |
| Mean without those 3 clips | +0.049 | +0.019 |
| Best clips (all hard, different speakers) | +1.41 (PT084, -3.0 dB), +0.61 (PT029, -2.4 dB), +0.56 (BL16, -5.5 dB) | +1.84 (NYU1025, -2.0 dB), +1.50 (LA9018, -5.0 dB), +0.31 (PT128, 0.9 dB) |
| Bootstrap 95 % CI of the mean | [+0.038, +0.209] | [+0.011, +0.254] |

**Bootstrap 95 % CI over clips, all noise types** (resample the clips 10,000 times; the range holds 95 % of the resampled means)

| Clips | Val | Test |
|---|---|---|
| All | +0.016 [-0.011, +0.044] | +0.004 [-0.036, +0.046] |
| BUS | -0.003 [-0.040, +0.034] | -0.036 [-0.141, +0.046] |
| CAF | -0.019 [-0.071, +0.029] | **-0.061 [-0.120, -0.009]** |
| PED | -0.010 [-0.048, +0.027] | +0.013 [-0.025, +0.056] |
| STR | **+0.112 [+0.038, +0.209]** | **+0.113 [+0.011, +0.254]** |

**Takeaway:**
- **The street gain is on hard street clips** (SNR < 0 dB): +0.21 dB on val and +0.41 dB on test, every seed. Easy and medium street clips gain little.
- **It is "a few big wins", not a general shift:** on a handful of very noisy street clips easy first recovers 1.4 to 1.8 dB more, while the typical street clip gains only about +0.03 dB. The big wins come from different speakers on val and test, so it is not one odd speaker.
- **It is not a "hard clips in general" effect:** hard bus and café clips do not gain (bus hard -0.07 on val, -0.21 on test).
- **Not explained by the SNR mix:** street has the most hard clips on val (16 of 38), but not on test (10 of 38), and the gain holds on both.
- **Overall, the curriculum is a tie:** the confidence interval for all clips includes zero on val and test. On test, easy first is slightly but clearly worse on café noise (-0.06 dB, interval below zero).
- Caveat: 9 to 16 clips per cell. Possible next check: listen to the 3 to 5 biggest-win clips (noisy, baseline, easy first).
