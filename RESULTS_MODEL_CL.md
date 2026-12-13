# Results: Model Curriculum (Model CL) & Combined CL

All numbers below are verified directly from SLURM logs and `evaluate.py` / `evaluate_model_CL.py` outputs using each run's best `-EMA` checkpoint (selected by validation SI-SDR).

- **Model CL (Progressive Depth):** starts training the NCSN++ U-Net with `K = 1` active residual block per resolution and unlocks one more every `MODEL_CURRICULUM_STAGE_EPOCHS` epochs (`1/3 → 2/3 → 3/3`). See [UNET_AND_MODEL_CURRICULUM_EXPLAINED.md](NeMoSimplified/curriculum/UNET_AND_MODEL_CURRICULUM_EXPLAINED.md).
- **Combined CL (`comb_cl_st10`):** synchronizes Model CL (`K = 1 → 2 → 3`) with Data CL (`easy_first`: easy → easy+medium → all) at 10 epochs/stage, matching model capacity to clip difficulty at every stage.
- **Verified stage lengths:** SLURM logs (`grep "[model-curriculum]"`) confirmed that all 7 earlier Kuma runs (`run1`–`run7`, Runs 27–33) switched at epochs **0, 10, 20** (`MODEL_CURRICULUM_STAGE_EPOCHS = 10`, default) because `STAGE_EPOCHS` (the data-curriculum variable) had been set instead. They are therefore grouped accurately as **`st10`** below. Runs **34–36 (`run1New`–`run3New`)** are the verified **`st50`** runs (`0, 50, 100`), Runs **37–38 (`run4New`, `run7New`)** are the verified **`st20`** runs (`0, 20, 40`), and Runs **39–41 (`comb_cl` `s0`, `s1`, `s2`)** are the 3 verified synchronized **`st10`** Combined CL seed runs.
- **Δ (delta):** cleaned metric minus noisy input.
  - Validation set (`dataset_val.json`, 178 clips, 30 speakers): noisy = `3.625 dB` SI-SDR, `1.156` PESQ, `0.511` ESTOI.
  - Test set (`dataset_test.json`, 175 clips, 30 unseen speakers): noisy = `4.485 dB` SI-SDR, `1.216` PESQ, `0.547` ESTOI.

---

## 1. Master Summary vs. No-Curriculum Baselines (Validation Set, 178 clips)

### 1a. Reference Baselines (no Model CL, from `RESULTS.md`)

| Model | Init | lr | Best ep | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Noisy input | – | – | – | 3.63 | 1.16 | 0.511 | 0 | 0 | 0 |
| Pretrained only (`predictive.nemo`) | pretrained | – | 0 | 11.47 | 1.71 | 0.688 | +7.85 | +0.56 | +0.177 |
| Fine-tune baseline (mean of 3: runs 5, 14, 16) | fine-tune | 1e-5 | 4–5 | 13.26 | 1.89 | 0.721 | +9.63 | +0.73 | +0.210 |
| Fine-tune baseline (run 1) | fine-tune | 1e-4 | 3 | 13.15 | 1.87 | 0.716 | +9.53 | +0.71 | +0.205 |
| **From scratch, NO curriculum (run 7)** | **scratch** | **1e-4** | **34** | **11.61** | **1.66** | **0.661** | **+7.99** | **+0.50** | **+0.150** |
| From scratch, Data CL `easy_first` 20 ep/st (run 9) | scratch | 1e-4 | 41 | 11.57 | 1.67 | 0.662 | +7.94 | +0.51 | +0.151 |
| From scratch, Data CL `hard_first` 20 ep/st (run 26) | scratch | 1e-4 | 44 | 11.33 | 1.64 | 0.658 | +7.70 | +0.48 | +0.147 |

### 1b. All Model CL & Combined CL Runs (Validation Set)

Bold = best among from-scratch runs. Run 4 is fine-tuned from `predictive.nemo` (compare against fine-tune baseline `13.15 dB`).

| Run | Kuma folder | CL type | lr | True ep/st | Pat. | Best ep (K) | Ep. done | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | `model_curriculum_30epochs` *(GNoto)* | FT Model CL | 1e-4 | 10 | 20 | 21 (3/3) | 30 | 12.77 | 1.83 | 0.705 | +9.15 | +0.67 | +0.194 |
| **39 (`comb_cl` s0)** | `combined_cl_easy_st10_lr1e-4_s0` | **Model + Data CL** | **1e-4** | **10** | **100** | **41 (3/3)** | **142** | **11.74** | **1.68** | **0.662** | **+8.12** | **+0.52** | **+0.151** |
| **40 (`comb_cl` s1)** | `combined_cl_easy_st10_lr1e-4_s1` | **Model + Data CL** | **1e-4** | **10** | **100** | **41 (3/3)** | **142** | 11.68 | 1.65 | 0.660 | +8.05 | +0.49 | +0.149 |
| **41 (`comb_cl` s2)** | `combined_cl_easy_st10_lr1e-4_s2` | **Model + Data CL** | **1e-4** | **10** | **100** | **42 (3/3)** | **143** | 11.70 | 1.66 | 0.660 | +8.08 | +0.50 | +0.149 |
| **Combined CL, mean of 3 (39–41)** | *`s0, s1, s2`* | **Model + Data CL** | **1e-4** | **10** | **100** | **41–42 (3/3)** | – | **11.71 ± 0.03** | **1.66 ± 0.01** | **0.661 ± 0.001** | **+8.08** | **+0.50** | **+0.150** |
| 28 | `mistake_run_model_st10/model_cl_run2_lr1e-4` | Model CL | 1e-4 | 10 | 150 | 43 (3/3) | early stop | 11.63 | 1.66 | 0.659 | +8.00 | +0.50 | +0.147 |
| 30 | `model_cl_run4_lr1e-4` | Model CL | 1e-4 | 10 | 100 | 44 (3/3) | 145 | 11.62 | 1.67 | 0.658 | +7.99 | +0.51 | +0.147 |
| 33 | `mistake_run_model_st10/model_cl_run7_lr3e-5_st20` | Model CL | 3e-5 | 10 | 100 | 39 (3/3) | 140 | 11.53 | 1.67 | 0.656 | +7.91 | +0.52 | +0.145 |
| 27 | `mistake_run_model_st10/model_cl_run1_lr1e-5` | Model CL | 1e-5 | 10 | 150 | 49 (3/3) | early stop | 11.40 | 1.65 | 0.647 | +7.78 | +0.49 | +0.135 |
| 31 | `model_cl_run5_lr1e-5_st10` | Model CL | 1e-5 | 10 | 100 | 155 (3/3) | 256 | 10.65 | 1.62 | 0.642 | +7.02 | +0.46 | +0.131 |
| 32 | `model_cl_run6_lr5e-6_st10` | Model CL | 5e-6 | 10 | 100 | 107 (3/3) | 208 | 10.93 | 1.66 | 0.646 | +7.31 | +0.50 | +0.135 |
| 29 | `mistake_run_model_st10/model_cl_run3_lr1e-6` | Model CL | 1e-6 | 10 | 150 | 265 (3/3) | early stop | 10.42 | 1.60 | 0.630 | +6.79 | +0.45 | +0.119 |
| 37 (`run4New`) | `model_cl_run4New_st20_lr1e-4_s0` | Model CL | 1e-4 | **20** | 100 | 46 (3/3) | 147 | 11.54 | 1.65 | 0.658 | +7.92 | +0.50 | +0.147 |
| 38 (`run7New`) | `model_cl_run7New_st20_lr3e-5_s0` | Model CL | 3e-5 | **20** | 100 | 33 (**2/3**) | 134 | 11.41 | 1.65 | 0.646 | +7.78 | +0.49 | +0.135 |
| 38b (`run7New` ep44) | `model_cl_run7New_st20_lr3e-5_s0` | Model CL | 3e-5 | **20** | 100 | 44 (3/3) | 134 | 11.40 | 1.65 | 0.651 | +7.77 | +0.49 | +0.140 |
| 35 (`run2New`) | `model_cl_run2New_st50_lr1e-4_s0` | Model CL | 1e-4 | **50** | 150 | 26 (**1/3**) | 177 | 11.34 | 1.61 | 0.639 | +7.72 | +0.45 | +0.128 |
| 34 (`run1New`) | `model_cl_run1New_st50_lr1e-5_s0` | Model CL | 1e-5 | **50** | 150 | 58 (**2/3**) | 209 | 11.04 | 1.61 | 0.635 | +7.42 | +0.46 | +0.124 |
| 34b (`run1New` ep100) | `model_cl_run1New_st50_lr1e-5_s0` | Model CL | 1e-5 | **50** | 150 | 100 (3/3) | 209 | 11.04 | 1.62 | 0.642 | +7.41 | +0.46 | +0.131 |
| 36 (`run3New`) | `model_cl_run3New_st50_lr1e-6_s0` | Model CL | 1e-6 | **50** | 150 | 122 (3/3) | 270 | 10.79 | 1.62 | 0.636 | +7.17 | +0.46 | +0.125 |

---

## 2. Learning Rate × True Stage Length Grid (Model CL Only, From Scratch, Val SI-SDR)

Values are validation SI-SDR in dB, with `(best epoch, active K)` in brackets.

| lr | 10 ep/stage (`st10`) | 20 ep/stage (`st20`) | 50 ep/stage (`st50`) |
|---|---|---|---|
| **1e-4** | **11.625** (ep 43, K=3) / **11.621** (ep 44, K=3) | 11.544 (ep 46, K=3) | 11.340 (ep 26, **K=1**) |
| **3e-5** | 11.533 (ep 39, K=3) | 11.409 (ep 33, **K=2**) / 11.395 (ep 44, K=3) | – |
| **1e-5** | 11.400 (ep 49, K=3) / 10.649 (ep 155, K=3) | – | 11.042 (ep 58, **K=2**) / 11.036 (ep 100, K=3) |
| **5e-6** | 10.932 (ep 107, K=3) | – | – |
| **1e-6** | 10.415 (ep 265, K=3) | – | 10.790 (ep 122, K=3) |

**Clear monotonic trend at high LR:**
- At **`lr=1e-4`**: `11.62 dB (st10)` → `11.54 dB (st20)` → `11.34 dB (st50)` (same monotonic drop holds on test: `12.42 → 12.25 → 12.09 dB`).
- At **`lr=3e-5`**: `11.53 dB (st10)` → `11.41 dB (st20)` (same drop holds on test: `12.24 → 12.11–12.14 dB`).
- At **very low LR (`1e-6`)**, the direction flips: `st50` (`10.79 dB` val / `11.42 dB` test) beats `st10` (`10.42 dB` val / `11.04 dB` test) by `+0.38 dB` on both splits.

---

## 3. Test Set: Model CL & Combined CL vs. No-Curriculum + Pathological Generalization (175 clips)

All models evaluated on the same unseen test set (`dataset_test.json`: 30 speakers — **9 healthy / 54 clips**, **19 pathological / 109 clips**, **2 unknown / 12 clips**).
Because test clips are slightly less noisy overall than validation clips (`4.49` vs `3.63 dB`), compare val and test on **ΔSI-SDR**. On test, pathological clips start *less* noisy than healthy clips (`4.51` vs `4.01 dB`), so any healthy–pathological gap is a genuine voice-type gap, not an SNR effect.

### 3a. Overall Test Performance vs. Baselines

| Model | Test SI-SDR | Test PESQ | Test ESTOI | Test ΔSI-SDR | Val ΔSI-SDR |
|---|---:|---:|---:|---:|---:|
| Noisy input | 4.49 | 1.216 | 0.547 | 0 | 0 |
| Pretrained only (`predictive.nemo`) | 12.35 | 1.852 | 0.739 | +7.87 | +7.85 |
| Fine-tune baseline, lr 1e-5 (mean of 3) | **14.10** | **2.060** | **0.767** | **+9.62** | +9.64 |
| **From scratch, NO curriculum (run 7)** | **12.36** | **1.790** | **0.706** | **+7.88** | **+7.99** |
| From scratch, Data CL `easy_first` (run 9) | 12.29 | 1.810 | **0.712** | +7.80 | +7.94 |
| **Combined Model CL + Data CL `st10`, mean of 3 (39–41)** | **12.49 ± 0.05** | 1.818 ± 0.008 | **0.711 ± 0.002** | **+8.00** | **+8.08** |
| &nbsp;&nbsp;↳ `comb_cl` s0 (run 39, K=3) | **12.54** | 1.826 | **0.712** | **+8.06** | +8.12 |
| &nbsp;&nbsp;↳ `comb_cl` s1 (run 40, K=3) | 12.45 | 1.810 | 0.709 | +7.97 | +8.05 |
| &nbsp;&nbsp;↳ `comb_cl` s2 (run 41, K=3) | 12.47 | 1.817 | **0.712** | +7.99 | +8.08 |
| Model CL `st10`, lr 1e-4 (run 28, K=3) | 12.42 | 1.826 | 0.709 | +7.94 | +8.00 |
| Model CL `st10`, lr 1e-4 (run 30, K=3) | 12.38 | 1.828 | 0.708 | +7.90 | +7.99 |
| Model CL `st20`, lr 1e-4 (run 37, K=3) | 12.25 | 1.806 | 0.709 | +7.77 | +7.92 |
| Model CL `st10`, lr 3e-5 (run 33, K=3) | 12.24 | 1.816 | 0.705 | +7.76 | +7.91 |
| Model CL `st10`, lr 1e-5 (run 27, K=3) | 12.16 | 1.808 | 0.698 | +7.68 | +7.78 |
| Model CL `st20`, lr 3e-5 (run 38b ep44, K=3) | 12.14 | 1.802 | 0.703 | +7.66 | +7.77 |
| Model CL `st20`, lr 3e-5 (run 38 ep33, K=2) | 12.11 | 1.801 | 0.695 | +7.62 | +7.78 |
| Model CL `st50`, lr 1e-4 (run 35, K=1) | 12.09 | 1.756 | 0.689 | +7.61 | +7.72 |
| Model CL `st50`, lr 1e-5 (run 34, K=2) | 11.71 | 1.763 | 0.687 | +7.22 | +7.42 |
| Model CL `st10`, lr 5e-6 (run 32, K=3) | 11.54 | **1.837** | 0.693 | +7.06 | +7.31 |
| Model CL `st50`, lr 1e-6 (run 36, K=3) | 11.42 | 1.769 | 0.684 | +6.93 | +7.17 |
| Model CL `st10`, lr 1e-5 (run 31, K=3) | 11.28 | 1.766 | 0.692 | +6.80 | +7.02 |
| Model CL `st10`, lr 1e-6 (run 29, K=3) | 11.04 | 1.765 | 0.677 | +6.56 | +6.79 |

### 3b. Does Model CL or Combined CL Generalize Better on Pathological Voices? (Test Set, SI-SDR)

`Gap in Δ` = `Healthy Δ − Pathological Δ` (smaller means more equal performance across healthy and pathological voices).

| Model | Healthy SI-SDR | Healthy Δ | Pathological SI-SDR | Pathological Δ | Gap in Δ (H − P) | Pathological PESQ / ESTOI |
|---|---:|---:|---:|---:|---:|---|
| Noisy input | 4.01 | 0 | 4.51 | 0 | – | 1.261 / 0.534 |
| Pretrained only (`predictive.nemo`) | 14.35 | +10.34 | 11.21 | +6.70 | **3.64 dB** | 1.780 / 0.700 |
| Fine-tune baseline, lr 1e-5 (mean of 3) | **14.95** | **+10.95** | **13.54** | **+9.03** | **1.92 dB** | – |
| **From scratch, NO curriculum (run 7)** | **13.33** | **+9.33** | **11.73** | **+7.22** | **2.11 dB** | – |
| From scratch, Data CL `easy_first` (run 9) | 13.22 | +9.22 | 11.69 | +7.18 | 2.04 dB | – |
| **Combined Model + Data CL `st10`, mean of 3 (39–41)** | **13.30 ± 0.02** | **+9.30** | **11.94 ± 0.07** | **+7.43** | **1.87 ± 0.04 dB** | 1.788 / **0.683** |
| &nbsp;&nbsp;↳ `comb_cl` s0 (run 39, K=3) | 13.33 | +9.32 | **12.02** | **+7.50** | **1.82 dB** | 1.797 / 0.684 |
| &nbsp;&nbsp;↳ `comb_cl` s1 (run 40, K=3) | 13.29 | +9.28 | 11.89 | +7.38 | 1.90 dB | 1.782 / 0.681 |
| &nbsp;&nbsp;↳ `comb_cl` s2 (run 41, K=3) | 13.29 | +9.28 | 11.92 | +7.41 | 1.88 dB | 1.784 / **0.685** |
| Model CL `st10`, lr 1e-4 (run 28, K=3) | 13.33 | +9.33 | 11.83 | +7.32 | 2.01 dB | 1.800 / 0.680 |
| Model CL `st10`, lr 1e-4 (run 30, K=3) | **13.40** | **+9.39** | 11.74 | +7.23 | 2.17 dB | 1.803 / 0.678 |
| Model CL `st20`, lr 1e-4 (run 37, K=3) | 13.27 | +9.26 | 11.60 | +7.09 | 2.17 dB | 1.770 / 0.679 |
| Model CL `st20`, lr 3e-5 (run 38b, K=3) | 13.10 | +9.09 | 11.53 | +7.01 | 2.08 dB | 1.772 / 0.675 |
| Model CL `st20`, lr 3e-5 (run 38, K=2) | 13.06 | +9.05 | 11.50 | +6.98 | 2.07 dB | 1.785 / 0.668 |
| Model CL `st50`, lr 1e-4 (run 35, K=1) | 13.03 | +9.03 | 11.48 | +6.97 | 2.06 dB | 1.732 / 0.661 |
| Model CL `st50`, lr 1e-5 (run 34, K=2) | 12.56 | +8.55 | 11.12 | +6.61 | 1.94 dB | 1.739 / 0.660 |
| Model CL `st10`, lr 5e-6 (run 32, K=3) | 12.46 | +8.45 | 10.95 | +6.43 | 2.02 dB | **1.807** / 0.663 |
| Model CL `st50`, lr 1e-6 (run 36, K=3) | 12.25 | +8.25 | 10.85 | +6.33 | 1.92 dB | 1.749 / 0.657 |
| Model CL `st10`, lr 1e-5 (run 31, K=3) | 12.16 | +8.15 | 10.69 | +6.17 | 1.98 dB | 1.742 / 0.663 |
| Model CL `st10`, lr 1e-6 (run 29, K=3) | 11.94 | +7.93 | 10.44 | +5.93 | 2.00 dB | 1.742 / 0.645 |

*(Sources: baselines from `RESULTS.md`; runs 29–32 from `slurm_logs/model_cl_eval/eval_cl-5247161.out`; runs 28 and 34–39 from `slurm_logs/model_cl_eval/eval_final-5285067.out`; runs 40–41 from `slurm_logs/model_cl_eval/eval_comb_seeds-*.out`.)*

**Answer on pathological generalization:**
1. **Model CL alone vs. From-Scratch NO-Curriculum Baseline (`run 7`): small or no gain.** The two `lr=1e-4, st10` Model CL runs reach **`11.83 dB` (`run 28`)** and **`11.74 dB` (`run 30`)** on pathological voices vs **`11.73 dB`** for `run 7` (`+0.01 to +0.10 dB`), with Healthy–Pathological Δ gaps of **`2.01` and `2.17 dB`** vs **`2.11 dB`**. Across all Model-CL-only runs (`st10`, `st20`, `st50`), the gap stays tightly around **1.92–2.17 dB**.
2. **Combined Model CL + Data CL (3 seeds: runs 39–41) consistently boosts pathological voices across EVERY seed:** on **healthy** speakers the 3-seed mean is virtually identical to the no-curriculum baseline (`13.30 ± 0.02` vs `13.33 dB`), while on **pathological** speakers **all 3 seeds beat every other from-scratch model**: **`11.94 ± 0.07 dB`** (`11.89`, `11.92`, `12.02 dB`, Δ `+7.43 dB`) — **`+0.21 dB` above no-curriculum (`11.73`)**, **`+0.16 dB` above Model CL alone (`11.74–11.83`)**, **`+0.25 dB` above Data CL alone (`11.69`)**, and **`+0.73 dB` above `predictive.nemo` (`11.21`)**. Every single seed narrows the Healthy–Pathological Δ gap (`1.82`, `1.88`, `1.90 dB`; mean **`1.87 ± 0.04 dB`**) below fine-tuning (`1.92 dB`), Model CL alone (`2.01–2.17 dB`), Data CL alone (`2.04 dB`), and no-curriculum (`2.11 dB`).
3. **Fine-tuning still wins in absolute quality:** fine-tuning `predictive.nemo` on PVQD reaches `13.54 dB` pathological SI-SDR (`+1.60 dB` above Combined CL mean).

---

## 4. Detailed Per-Condition Tables

### 4a. Combined CL (3 seeds: `runs 39–41`) & `st20` (`runs 37–38b`) on Validation Set

Every `all` SI-SDR matches its checkpoint filename to 3 decimal places (`11.742`, `11.679`, `11.704`, `11.544`, `11.409`, `11.395`).
CSVs: `experiments/model_cl_eval/final_new_val.csv`, `experiments/model_cl_eval/comb_cl_seeds_val.csv`.

**SI-SDR (dB)**

| Clips | n | SNR in | Noisy | Run 39 (`comb` s0) | Run 40 (`comb` s1) | Run 41 (`comb` s2) | Run 37 (`1e-4, st20`, K=3) | Run 38 (`3e-5, st20`, K=2) | Run 38b (`3e-5, st20`, K=3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 178 | 3.62 | 3.625 | **11.742** | 11.679 | 11.704 | 11.544 | 11.409 | 11.395 |
| Healthy | 36 | 4.52 | 4.517 | **13.793** | 13.712 | 13.758 | 13.603 | 13.473 | 13.513 |
| Pathological | 130 | 3.31 | 3.315 | **11.152** | 11.108 | 11.148 | 10.967 | 10.823 | 10.794 |
| Unknown | 12 | 4.27 | 4.307 | **11.979** | 11.773 | 11.562 | 11.614 | 11.566 | 11.557 |
| *Gap in Δ (H − P)* | – | – | – | *1.439* | *1.402* | *1.408* | *1.434* | *1.448* | *1.517* |
| Easy (≥7 dB) | 55 | 10.61 | 10.615 | 17.003 | 16.959 | **17.033** | 16.842 | 16.743 | 16.752 |
| Medium (0–7 dB) | 66 | 3.50 | 3.482 | **12.112** | 12.052 | 12.060 | 11.951 | 11.777 | 11.767 |
| Hard (<0 dB) | 57 | -2.98 | -2.956 | **6.236** | 6.153 | 6.150 | 5.960 | 5.835 | 5.796 |
| BUS | 44 | 3.91 | 3.909 | **13.687** | 13.529 | 13.625 | 13.541 | 13.385 | 13.333 |
| CAF | 46 | 4.02 | 3.986 | **11.818** | 11.747 | 11.696 | 11.521 | 11.283 | 11.364 |
| PED | 50 | 3.40 | 3.405 | **10.323** | 10.284 | 10.306 | 10.089 | 10.049 | 9.996 |
| STR | 38 | 3.11 | 3.146 | 11.264 | 11.292 | **11.329** | 11.173 | 11.062 | 11.030 |

**PESQ / ESTOI (Validation)**

| Metric / Group | Noisy | Run 39 (`comb` s0) | Run 40 (`comb` s1) | Run 41 (`comb` s2) | Run 37 (`1e-4, st20`) | Run 38 (`3e-5, st20`, K=2) | Run 38b (`3e-5, st20`, K=3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PESQ — All** | 1.156 | **1.675** | 1.650 | 1.655 | 1.652 | 1.647 | 1.648 |
| PESQ — Healthy / Path. | 1.176 / 1.155 | **1.913 / 1.619** | 1.875 / 1.595 | 1.890 / 1.600 | 1.893 / 1.594 | 1.877 / 1.593 | 1.890 / 1.590 |
| PESQ — Easy / Med / Hard | 1.327 / 1.100 / 1.055 | **2.137 / 1.649 / 1.260** | 2.109 / 1.610 / 1.254 | 2.117 / 1.625 / 1.243 | 2.121 / 1.617 / 1.241 | 2.100 / 1.623 / 1.236 | 2.104 / 1.623 / 1.236 |
| **ESTOI — All** | 0.511 | **0.662** | 0.660 | 0.660 | 0.658 | 0.646 | 0.651 |
| ESTOI — Healthy / Path. | 0.593 / 0.483 | **0.757 / 0.626** | 0.753 / 0.625 | 0.751 / **0.626** | 0.754 / 0.623 | 0.739 / 0.612 | 0.744 / 0.616 |
| ESTOI — Easy / Med / Hard | 0.716 / 0.506 / 0.319 | 0.825 / **0.685 / 0.477** | **0.826** / 0.679 / 0.476 | **0.826** / 0.683 / 0.475 | 0.825 / 0.679 / 0.473 | 0.819 / 0.669 / 0.453 | 0.822 / 0.675 / 0.457 |

### 4b. Corrected `st50` Runs on Validation Set (178 clips, evaluated at true `@K`)

CSV: `/scratch/mariesen/cs433-project/experiments/model_cl_eval/st50_new_val.csv`.

**SI-SDR (dB)**

| Clips | n | SNR in | Noisy | Run 34 (`1e-5`, K=2, ep58) | Run 34b (`1e-5`, K=3, ep100) | Run 35 (`1e-4`, K=1, ep26) | Run 36 (`1e-6`, K=3, ep122) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All** | 178 | 3.62 | 3.625 | 11.042 | 11.036 | **11.340** | 10.790 |
| Healthy | 36 | 4.52 | 4.517 | 13.042 | 13.079 | **13.252** | 12.715 |
| Pathological | 130 | 3.31 | 3.315 | 10.464 | 10.446 | **10.795** | 10.234 |
| Unknown | 12 | 4.27 | 4.307 | 11.301 | 11.300 | **11.514** | 11.043 |
| *Gap in Δ (H − P)* | – | – | – | *1.376* | *1.431* | *1.255* | *1.279* |
| Easy (≥7 dB) | 55 | 10.61 | 10.615 | 16.431 | 16.378 | **16.628** | 16.061 |
| Medium (0–7 dB) | 66 | 3.50 | 3.482 | 11.438 | 11.484 | **11.684** | 11.215 |
| Hard (<0 dB) | 57 | -2.98 | -2.956 | 5.384 | 5.362 | **5.839** | 5.214 |
| BUS / CAF / PED / STR | 44/46/50/38 | – | 3.91 / 3.99 / 3.41 / 3.15 | 12.92 / 10.97 / 9.68 / 10.75 | 13.02 / 10.97 / 9.65 / 10.65 | **13.29 / 11.30 / 9.91 / 11.02** | 12.79 / 10.74 / 9.28 / 10.51 |

**PESQ / ESTOI (Validation, `st50`)**

| Metric / Group | Noisy | Run 34 (`1e-5`, K=2) | Run 34b (`1e-5`, K=3) | Run 35 (`1e-4`, K=1) | Run 36 (`1e-6`, K=3) |
|---|---:|---:|---:|---:|---:|
| **PESQ — All** | 1.156 | 1.611 | **1.619** | 1.610 | 1.618 |
| PESQ — Healthy / Pathological | 1.176 / 1.155 | 1.820 / 1.559 | 1.825 / **1.570** | **1.831** / 1.556 | 1.816 / 1.569 |
| **ESTOI — All** | 0.511 | 0.635 | **0.642** | 0.639 | 0.636 |
| ESTOI — Healthy / Pathological | 0.593 / 0.483 | 0.728 / 0.601 | **0.738 / 0.607** | 0.731 / 0.604 | 0.734 / 0.599 |

### 4c. Test Set Per-Condition SI-SDR: Combined CL (3 seeds), `st20`, `st50`, and Best `st10`

CSVs: `experiments/model_cl_eval/final_new_test.csv`, `experiments/model_cl_eval/comb_cl_seeds_test.csv`.

| Clips | n | Noisy | Run 39 (`comb` s0) | Run 40 (`comb` s1) | Run 41 (`comb` s2) | Run 28 (`1e-4, st10`) | Run 37 (`1e-4, st20`) | Run 38b (`3e-5, st20`, K=3) | Run 35 (`1e-4, st50`, K=1) | Run 34 (`1e-5, st50`, K=2) | Run 36 (`1e-6, st50`, K=3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 175 | 4.485 | **12.543** | 12.451 | 12.470 | 12.420 | 12.251 | 12.142 | 12.094 | 11.707 | 11.417 |
| Healthy | 54 | 4.005 | 13.329 | 13.285 | 13.289 | **13.332** | 13.265 | 13.099 | 13.034 | 12.557 | 12.254 |
| Pathological | 109 | 4.514 | **12.017** | 11.890 | 11.919 | 11.830 | 11.604 | 11.525 | 11.480 | 11.123 | 10.846 |
| Unknown | 12 | 6.388 | 13.781 | **13.799** | 13.794 | 13.675 | 13.561 | 13.448 | 13.439 | 13.189 | 12.840 |
| Easy (≥7 dB) | 72 | 10.293 | 16.660 | **16.674** | 16.663 | 16.576 | 16.552 | 16.391 | 16.284 | 16.014 | 15.693 |
| Medium (0–7 dB) | 57 | 3.270 | **12.682** | 12.552 | 12.642 | 12.499 | 12.389 | 12.219 | 12.146 | 11.840 | 11.553 |
| Hard (<0 dB) | 46 | -3.100 | **5.926** | 5.716 | 5.695 | 5.816 | 5.348 | 5.397 | 5.470 | 4.800 | 4.555 |
| BUS | 43 | 4.662 | 14.439 | **14.494** | 14.466 | 14.427 | 14.253 | 14.040 | 14.039 | 13.725 | 13.437 |
| CAF | 44 | 4.135 | **12.361** | 12.113 | 12.109 | 12.106 | 11.995 | 11.849 | 11.808 | 11.302 | 11.052 |
| PED | 50 | 4.917 | **11.492** | 11.355 | 11.441 | 11.280 | 11.083 | 11.049 | 11.025 | 10.555 | 10.359 |
| STR | 38 | 4.122 | 11.993 | 11.973 | 11.984 | **12.013** | 11.818 | 11.775 | 11.630 | 11.407 | 10.946 |

### 4d. All Earlier `st10` Runs on Validation & Test (all `K=3/3`)

**Validation SI-SDR (dB)**

| Clips | n | Noisy | Run 4 (FT) | Run 28 (1e-4) | Run 30 (1e-4) | Run 33 (3e-5) | Run 27 (1e-5) | Run 31 (1e-5) | Run 32 (5e-6) | Run 29 (1e-6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 178 | 3.625 | 12.77 | **11.625** | 11.621 | 11.533 | 11.400 | 10.649 | 10.932 | 10.415 |
| Easy / Med / Hard | 55/66/57 | 10.62 / 3.48 / -2.96 | 17.94 / 13.04 / 7.48 | 16.91 / **11.99** / **6.10** | **16.96** / 11.96 / 6.08 | 16.83 / 11.86 / 6.05 | 16.69 / 11.78 / 5.85 | 15.62 / 11.12 / 5.31 | 16.12 / 11.35 / 5.45 | 15.62 / 10.85 / 4.89 |
| BUS / CAF / PED / STR | 44/46/50/38 | 3.91 / 3.99 / 3.41 / 3.15 | 14.70 / 12.93 / 11.40 / 12.15 | 13.56 / **11.63** / 10.15 / **11.33** | **13.60** / 11.54 / **10.19** / 11.32 | 13.45 / 11.45 / 10.10 / 11.29 | 13.33 / 11.33 / 9.95 / 11.18 | 12.46 / 10.64 / 9.30 / 10.35 | 13.03 / 10.76 / 9.44 / 10.67 | 12.42 / 10.29 / 8.95 / 10.17 |

**Test SI-SDR (dB)** *(CSV: `experiments/model_cl_eval/old_K3_results/model_cl_eval_test_all.csv`)*

| Clips | n | Noisy | Pretrained | Run 28 (1e-4) | Run 30 (1e-4) | Run 33 (3e-5) | Run 27 (1e-5) | Run 31 (1e-5) | Run 32 (5e-6) | Run 29 (1e-6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 175 | 4.485 | 12.351 | **12.420** | 12.384 | 12.242 | 12.162 | 11.284 | 11.543 | 11.040 |
| Easy / Med / Hard | 72/57/46 | 10.29 / 3.27 / -3.10 | 16.15 / 13.04 / 5.55 | **16.58 / 12.50 / 5.82** | 16.57 / 12.44 / 5.76 | 16.43 / 12.33 / 5.57 | 16.30 / 12.19 / 5.66 | 15.23 / 11.51 / 4.82 | 15.69 / 11.57 / 5.03 | 15.14 / 11.11 / 4.54 |
| BUS / CAF / PED / STR | 43/44/50/38 | 4.66 / 4.14 / 4.92 / 4.12 | 14.33 / 12.57 / 10.88 / 11.79 | **14.43** / 12.11 / **11.28** / **12.01** | 14.33 / **12.16** / 11.26 / 11.93 | 14.26 / 11.88 / 11.08 / 11.90 | 14.09 / 11.96 / 11.02 / 11.71 | 13.19 / 11.08 / 10.14 / 10.88 | 13.40 / 11.38 / 10.38 / 11.16 | 12.92 / 10.80 / 9.94 / 10.64 |

---

## 5. Depth Ablation at Inference (`@1`, `@2`, `@3` on Trained `K=3` Models, Val Set)

Evaluated with `evaluate_model_CL.py` on two converged `K=3/3` `st10` checkpoints (`slurm_logs/model_cl_eval/eval_on_valSet_cl-5249206.out`).

| Checkpoint | Depth `K` | All SI-SDR (dB) | Healthy SI-SDR | Pathological SI-SDR | Gap in Δ (H − P) | All PESQ | All ESTOI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Noisy input | – | 3.625 | 4.517 | 3.315 | – | 1.156 | 0.511 |
| **Run 28 (`1e-4, st10`, ep 43)** | `@1` (1/3) | 7.234 | 8.836 | 6.832 | 0.802 | 1.333 | 0.537 |
| **Run 28 (`1e-4, st10`, ep 43)** | `@2` (2/3) | 10.786 | 12.670 | 10.265 | 1.203 | 1.540 | 0.634 |
| **Run 28 (`1e-4, st10`, ep 43)** | `@3` (3/3) | **11.625** | **13.596** | **11.058** | 1.336 | **1.658** | **0.659** |
| **Run 27 (`1e-5, st10`, ep 49)** | `@1` (1/3) | 7.098 | 8.524 | 6.760 | 0.562 | 1.275 | 0.530 |
| **Run 27 (`1e-5, st10`, ep 49)** | `@2` (2/3) | 10.249 | 12.140 | 9.781 | 1.157 | 1.471 | 0.612 |
| **Run 27 (`1e-5, st10`, ep 49)** | `@3` (3/3) | **11.400** | **13.325** | **10.864** | 1.259 | **1.649** | **0.647** |

**What this proves:**
- Once full-depth training converges at `K=3`, all 3 blocks per resolution are actively co-adapted: truncating back to `K=1` drops `-4.39 dB` (`11.63 → 7.23 dB`) and `K=2` drops `-0.84 dB` (`11.63 → 10.79 dB`).
- Comparing `Run 28@1` (`7.23 dB`, truncated `K=3` model) against `Run 35@1` (`11.34 dB` val / `12.09 dB` test, best checkpoint trained directly at `K=1`) shows a 1-block-per-resolution U-Net already achieves `12.09 dB` on test, while unlocking blocks 2 and 3 adds `+0.33 dB` SI-SDR, `+0.07` PESQ, and `+0.020` ESTOI (`12.42 dB / 1.826 / 0.709`).

---

## 6. Key Takeaways (Report-Ready)

1. **Combined Model CL + Data CL (3 seeds: runs 39–41) is consistently the strongest from-scratch method on both validation and test:**
   - **Validation:** **`11.71 ± 0.03 dB`** (`11.68`, `11.70`, `11.74 dB` — **all 3 seeds beat every other from-scratch model**: `+0.10 dB` over scratch baseline `11.61`, `+0.09 dB` over Model CL alone `11.62`, `+0.14 dB` over Data CL alone `11.57`).
   - **Test:** **`12.49 ± 0.05 dB`** (`12.45`, `12.47`, `12.54 dB` — **all 3 seeds beat every other from-scratch model**: `+0.13 dB` over scratch baseline `12.36`, `+0.14 dB` over pretrained-only `12.35`, `+0.09 dB` over Model CL alone `12.40`, `+0.20 dB` over Data CL alone `12.29`), PESQ `1.818 ± 0.008`, ESTOI `0.711 ± 0.002`.
   - **Why it works:** synchronizing shallow depth (`K=1`) with easy clips (`SNR ≥ 7 dB`) prevents a full-capacity network from overfitting the small easy subset early while avoiding forcing a shallow 1-block network to handle `-6 dB` clips prematurely.
2. **Pathological voice generalization:**
   - **Model CL alone** ties or slightly edges the no-curriculum scratch baseline (`11.74–11.83` vs `11.73 dB` pathological SI-SDR; Healthy–Pathological Δ gap `2.01–2.17` vs `2.11 dB`).
   - **Combined CL (3 seeds)** keeps healthy performance equal (`13.30 ± 0.02` vs `13.33 dB`) while consistently lifting **pathological voices to `11.94 ± 0.07 dB`** (`11.89–12.02 dB` — every seed beats every other from-scratch model: **`+0.21 dB` over no-curriculum**, **`+0.16 dB` over Model CL alone**, **`+0.25 dB` over Data CL alone**, **`+0.73 dB` over `predictive.nemo`**), achieving the **narrowest Healthy–Pathological Δ gap (`1.87 ± 0.04 dB`; every seed `1.82–1.90 dB`)** of any model in the project.
3. **Stage length (`10` vs `20` vs `50` ep/stage) interacts strongly with learning rate:**
   - At high LR (`1e-4`, `3e-5`), **shorter stages strictly win** (`10 > 20 > 50` on both val and test: `12.42 → 12.25 → 12.09 dB` at `1e-4`). Long stages (`st50`) let `K=1` peak at epoch 26 and overfit before deeper blocks unlock.
   - At very low LR (`1e-6`), **longer stages help** (`st50` beats `st10` by `+0.38 dB` on both val and test: `11.42` vs `11.04 dB`).
4. **Pretraining still dominates overall:** fine-tuning `predictive.nemo` (`14.10 dB` test, `13.54 dB` pathological) stays ~`1.6 dB` ahead of the best from-scratch model, and Model CL hurts fine-tuning (`12.77` vs `13.15–13.26 dB` val) because skipping pretrained blocks disrupts co-adapted WSJ0 weights.
