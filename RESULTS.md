# Results

## Summary table

All numbers are on the **validation set** (178 clips, 30 speakers the model never trains on), at the **best epoch** of each run.
Δ = run minus noisy input (how much the model improved the audio).

| Run | Curriculum | Epochs done | Best epoch | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---|---|---|---|---|---|
| Noisy input (no model) | – | – | – | 3.63 | 1.16 | 0.511 | 0 | 0 | 0 |
| 0. Pretrained only (no fine-tuning) | – | 0 | – | 11.47 | 1.71 | 0.688 | +7.85 | +0.56 | +0.177 |
| 1. Baseline | none (shuffle) | 24 (early stop) | 3 | **13.15** | 1.87 | 0.716 | +9.53 | +0.71 | +0.205 |
| 2. Easy first | easy_first, 3 ep/stage | 30 (all) | 10 | 13.04 | 1.86 | 0.714 | +9.41 | +0.70 | +0.203 |
| 3. Hard first | hard_first, 3 ep/stage | 29 (through epoch 28) | 8 | 12.975 | 1.853 | 0.713 | +9.35 | +0.69 | +0.202 |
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