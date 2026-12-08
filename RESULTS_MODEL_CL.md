# Results: Model Curriculum (Model CL) only

All numbers are on the **validation set** (178 clips) at the **best epoch** of each run (best `-EMA` checkpoint by val SI-SDR). Δ = run minus noisy input (3.625 dB, 1.156, 0.511). Run numbers match the main Results file.

**Model CL** means the network starts with fewer active residual blocks and gets more as training goes on (1/3, 2/3, then 3/3 of the blocks per resolution). `STAGE_EPOCHS` is the number of epochs per stage. I have not checked in the code how it maps to the stages in the from-scratch runs.

## 1. Summary table

| Run | Init | lr | Epochs per stage | Patience | Best epoch | Epochs done | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR | ΔPESQ | ΔESTOI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | fine-tune `predictive.nemo` | 1e-4 | 10 | 20 | 21 | 30 (all) | 12.77 | 1.83 | 0.705 | +9.15 | +0.67 | +0.194 |
| 27 | scratch | 1e-5 | 50 | 150 | 48 | – | 11.40 | 1.65 | 0.647 | +7.78 | +0.49 | +0.135 |
| 28 | scratch | 1e-4 | 50 | 150 | 43 | – | **11.63** | 1.66 | **0.659** | +8.00 | +0.50 | +0.147 |
| 29 | scratch | 1e-6 | 50 | 150 | 265 | – | 10.42 | 1.60 | 0.630 | +6.79 | +0.45 | +0.119 |
| 30 | scratch | 1e-4 | 10 | 100 | 44 | 145 (early stop) | 11.62 | 1.67 | 0.658 | +7.99 | +0.51 | +0.147 |
| 31 | scratch | 1e-5 | 10 | 100 | 155 | 256 | 10.65 | 1.62 | 0.642 | +7.02 | +0.46 | +0.131 |
| 32 | scratch | 5e-6 | 10 | 100 | 107 | 208 | 10.93 | 1.66 | 0.646 | +7.31 | +0.50 | +0.135 |
| 33 | scratch | 3e-5 | 20 | 100 | 39 | 140 | 11.53 | **1.67** | 0.656 | +7.91 | +0.52 | +0.145 |

Bold = best among the from-scratch Model CL runs (27 to 33). Run 4 is fine-tuned from pretrained weights, so it is not comparable with those.

Folders on Kuma (`/scratch/mariesen/cs433-project/experiments/`): runs 27 to 29 = `model_cl_run1_lr1e-5`, `model_cl_run2_lr1e-4`, `model_cl_run3_lr1e-6`. Runs 30 to 33 = `model_cl_run4_lr1e-4`, `model_cl_run5_lr1e-5_st10`, `model_cl_run6_lr5e-6_st10`, `model_cl_run7_lr3e-5_st20`. Run 4 was trained on GNoto (`/home/experiments/model_curriculum_30epochs`).

Early stopping is verified in the log for run 30 ("did not improve in the last 100 records"). Runs 31 to 33 show the same pattern (last epoch = best + 101), but I have not checked their logs.

## 2. Reference runs (same val set, no Model CL)

| Model | SI-SDR (dB) | PESQ | ESTOI | ΔSI-SDR |
|---|---|---|---|---|
| Noisy input | 3.63 | 1.16 | 0.511 | 0 |
| Pretrained only | 11.47 | 1.71 | 0.688 | +7.85 |
| Fine-tune baseline, lr 1e-5, mean of 3 (runs 5, 14, 16) | 13.26 | 1.89 | 0.721 | +9.63 |
| Fine-tune baseline, lr 1e-4 (run 1) | 13.15 | 1.87 | 0.716 | +9.53 |
| From scratch, baseline (run 7) | 11.61 | 1.66 | 0.661 | +7.99 |
| From scratch, easy first, 20 ep/stage (run 9) | 11.57 | 1.67 | 0.662 | +7.94 |
| From scratch, easy first, 100 ep/stage (run 8) | 11.15 | 1.66 | 0.654 | +7.53 |
| From scratch, hard first, 20 ep/stage (run 26) | 11.33 | 1.64 | 0.658 | +7.70 |

## 3. Learning rate × stage length (from scratch, val SI-SDR in dB, best epoch in brackets)

| lr | 10 ep/stage | 20 ep/stage | 50 ep/stage |
|---|---|---|---|
| 1e-4 | 11.621 (44) | – | 11.625 (43) |
| 3e-5 | – | 11.533 (39) | – |
| 1e-5 | 10.649 (155) | – | 11.400 (48) |
| 5e-6 | 10.932 (107) | – | – |
| 1e-6 | – | – | 10.415 (265) |

## 4. Per-condition evaluation (val set)

Run 4 is evaluated with the same `evaluate.py` (GNoto). Bold = best among the from-scratch runs 27 to 33.

**SI-SDR (dB)**

| Clips | n | Noisy | Run 4 (FT, 1e-4, st 10) | Run 27 (1e-5, st 50) | Run 28 (1e-4, st 50) | Run 29 (1e-6, st 50) | Run 30 (1e-4, st 10) | Run 31 (1e-5, st 10) | Run 32 (5e-6, st 10) | Run 33 (3e-5, st 20) |
|---|---|---|---|---|---|---|---|---|---|---|
| **All** | 178 | 3.625 | 12.77 | 11.400 | **11.625** | 10.415 | 11.621 | 10.649 | 10.932 | 11.533 |
| Easy (≥7 dB) | 55 | 10.615 | 17.94 | 16.692 | 16.914 | 15.620 | **16.955** | 15.621 | 16.115 | 16.829 |
| Medium (0–7 dB) | 66 | 3.482 | 13.04 | 11.783 | **11.990** | 10.850 | 11.960 | 11.121 | 11.348 | 11.858 |
| Hard (<0 dB) | 57 | -2.956 | 7.48 | 5.851 | **6.100** | 4.890 | 6.082 | 5.306 | 5.448 | 6.045 |
| BUS | 44 | 3.909 | 14.70 | 13.327 | 13.555 | 12.420 | **13.597** | 12.461 | 13.028 | 13.449 |
| CAF | 46 | 3.986 | 12.93 | 11.325 | **11.628** | 10.294 | 11.537 | 10.637 | 10.762 | 11.450 |
| PED | 50 | 3.405 | 11.40 | 9.945 | 10.151 | 8.953 | **10.185** | 9.297 | 9.441 | 10.104 |
| STR | 38 | 3.146 | 12.15 | 11.175 | **11.327** | 10.166 | 11.324 | 10.345 | 10.671 | 11.293 |

**PESQ**

| Clips | n | Noisy | Run 4 | Run 27 | Run 28 | Run 29 | Run 30 | Run 31 | Run 32 | Run 33 |
|---|---|---|---|---|---|---|---|---|---|---|
| **All** | 178 | 1.156 | 1.83 | 1.647 | 1.658 | 1.603 | 1.670 | 1.617 | 1.659 | **1.673** |
| Easy (≥7 dB) | 55 | 1.327 | 2.38 | 2.107 | 2.117 | 2.029 | 2.144 | 2.036 | 2.115 | **2.150** |
| Medium (0–7 dB) | 66 | 1.100 | 1.80 | 1.612 | 1.628 | 1.570 | 1.627 | 1.583 | 1.620 | **1.636** |
| Hard (<0 dB) | 57 | 1.055 | 1.33 | 1.244 | 1.252 | 1.230 | 1.263 | 1.252 | **1.264** | 1.255 |
| BUS | 44 | 1.250 | 2.09 | 1.871 | 1.893 | 1.780 | **1.911** | 1.781 | 1.889 | 1.903 |
| CAF | 46 | 1.112 | 1.72 | 1.528 | 1.525 | 1.498 | 1.533 | 1.517 | 1.549 | **1.552** |
| PED | 50 | 1.129 | 1.69 | 1.529 | 1.531 | 1.502 | 1.542 | 1.540 | 1.528 | **1.551** |
| STR | 38 | 1.134 | 1.84 | 1.686 | 1.715 | 1.657 | **1.726** | 1.650 | 1.698 | 1.713 |

**ESTOI**

| Clips | n | Noisy | Run 4 | Run 27 | Run 28 | Run 29 | Run 30 | Run 31 | Run 32 | Run 33 |
|---|---|---|---|---|---|---|---|---|---|---|
| **All** | 178 | 0.511 | 0.705 | 0.647 | **0.659** | 0.630 | 0.658 | 0.642 | 0.646 | 0.656 |
| Easy (≥7 dB) | 55 | 0.716 | 0.859 | 0.818 | 0.824 | 0.805 | **0.826** | 0.810 | 0.815 | 0.825 |
| Medium (0–7 dB) | 66 | 0.506 | 0.725 | 0.668 | **0.680** | 0.656 | 0.679 | 0.665 | 0.665 | 0.677 |
| Hard (<0 dB) | 57 | 0.319 | 0.533 | 0.456 | **0.474** | 0.431 | 0.471 | 0.454 | 0.460 | 0.470 |
| BUS | 44 | 0.641 | 0.795 | 0.752 | 0.757 | 0.731 | 0.757 | 0.742 | 0.749 | **0.758** |
| CAF | 46 | 0.475 | 0.684 | 0.613 | **0.636** | 0.596 | 0.632 | 0.619 | 0.613 | 0.630 |
| PED | 50 | 0.428 | 0.636 | 0.571 | 0.583 | 0.557 | **0.584** | 0.567 | 0.577 | 0.577 |
| STR | 38 | 0.515 | 0.718 | 0.665 | 0.671 | 0.651 | 0.672 | 0.654 | 0.657 | **0.674** |

## 5. Takeaways

- **Pretraining matters most.** Fine-tuned Model CL (run 4, 12.77 dB) is about 1.1 dB above the best from-scratch Model CL run (11.63 dB). It is still 0.5 dB below the plain fine-tune baseline at lr 1e-5 (13.26 dB) and 0.38 dB below the lr 1e-4 baseline (13.15 dB). In fine-tuning, Model CL does not help.
- **From scratch, Model CL is a tie with no curriculum.** The best runs (28: 11.625, 30: 11.621) are level with the from-scratch baseline (run 7: 11.61) and the easy-first schedule (run 9: 11.57). The differences are 0.01 to 0.05 dB, far below what one run on 178 clips can resolve.
- **Learning rate:** 1e-4 is best (11.62 to 11.63 dB), 3e-5 is 0.09 dB behind, and 1e-5, 5e-6 and 1e-6 are clearly worse. Low rates peak much later (epoch 107 to 265, against 39 to 48 for lr ≥ 3e-5) and end lower. Run 29 (1e-6) peaked at epoch 265 and is probably too slow to converge in the time it had.
- **Stage length:** at lr 1e-4, 10 and 50 epochs per stage give the same score (11.621 against 11.625). At lr 1e-5, 10 epochs per stage is 0.75 dB worse than 50 (10.65 against 11.40). Run 32 (5e-6) scores higher than run 31 (1e-5), which breaks the expected trend, so run 31 may be a bad run. A repeat with `SEED=1` and `SEED=2` would show it.
- **Per condition:** runs 28 and 30 trade first place (SI-SDR: run 28 wins 4 of 8 rows, run 30 wins 4; STR is tied at 11.327 and 11.324). Run 33 (3e-5, 20 ep/stage) has the best PESQ on most rows. All runs rank in the same order on every noise type and level, with hard clips about 10 dB below easy ones.
- **Caveat:** one run per setting on 178 validation clips. Model CL has no test-set numbers yet, and the best epochs were chosen on validation.
- **Possible next steps:** repeat runs 28 and 30 with 2 seeds, or evaluate them once on the test set next to run 7.


## 6. Test-set evaluation (175 clips)

All numbers are evaluated on the **test set** using `dataset_test.json` (175 clips). These results are separate from the validation results above. Bold = best among the from-scratch Model CL runs (27 to 33).

Evaluation manifest: `/scratch/mariesen/cs433-project/data/pvqd_enh_chime/dataset_test.json`

Per-clip scores: `/scratch/mariesen/cs433-project/experiments/model_cl_eval_test_all.csv`

**SI-SDR (dB)**

| Clips | n | Noisy | Pretrained | Run 27 | Run 28 | Run 29 | Run 30 | Run 31 | Run 32 | Run 33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 175 | 4.485 | 12.351 | 12.162 | **12.420** | 11.040 | 12.384 | 11.284 | 11.543 | 12.242 |
| Easy (≥7 dB) | 72 | 10.293 | 16.153 | 16.297 | **16.576** | 15.141 | 16.573 | 15.231 | 15.689 | 16.433 |
| Medium (0–7 dB) | 57 | 3.270 | 13.039 | 12.186 | **12.499** | 11.110 | 12.437 | 11.513 | 11.566 | 12.334 |
| Hard (<0 dB) | 46 | -3.100 | 5.550 | 5.659 | **5.816** | 4.536 | 5.763 | 4.820 | 5.025 | 5.569 |
| BUS | 43 | 4.662 | 14.334 | 14.093 | **14.427** | 12.917 | 14.327 | 13.185 | 13.404 | 14.259 |
| CAF | 44 | 4.135 | 12.566 | 11.956 | 12.106 | 10.801 | **12.159** | 11.075 | 11.378 | 11.884 |
| PED | 50 | 4.917 | 10.883 | 11.024 | **11.280** | 9.940 | 11.256 | 10.137 | 10.380 | 11.084 |
| STR | 38 | 4.122 | 11.792 | 11.711 | **12.013** | 10.642 | 11.932 | 10.881 | 11.160 | 11.897 |

**PESQ**

| Clips | n | Noisy | Pretrained | Run 27 | Run 28 | Run 29 | Run 30 | Run 31 | Run 32 | Run 33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 175 | 1.216 | 1.852 | 1.808 | 1.826 | 1.765 | 1.828 | 1.766 | **1.837** | 1.816 |
| Easy (≥7 dB) | 72 | 1.403 | 2.252 | 2.218 | 2.236 | 2.154 | 2.252 | 2.133 | **2.264** | 2.237 |
| Medium (0–7 dB) | 57 | 1.120 | 1.762 | 1.699 | **1.730** | 1.672 | 1.721 | 1.701 | 1.728 | 1.712 |
| Hard (<0 dB) | 46 | 1.045 | 1.338 | 1.302 | 1.302 | 1.272 | 1.298 | 1.271 | **1.303** | 1.285 |
| BUS | 43 | 1.369 | 2.170 | 2.126 | **2.149** | 2.036 | 2.109 | 1.981 | 2.134 | 2.131 |
| CAF | 44 | 1.165 | 1.786 | 1.694 | 1.694 | 1.671 | 1.700 | 1.667 | **1.763** | 1.684 |
| PED | 50 | 1.170 | 1.665 | 1.671 | 1.705 | 1.672 | **1.726** | 1.684 | 1.694 | 1.690 |
| STR | 38 | 1.165 | 1.816 | 1.761 | 1.772 | 1.691 | **1.791** | 1.744 | 1.773 | 1.777 |

**ESTOI**

| Clips | n | Noisy | Pretrained | Run 27 | Run 28 | Run 29 | Run 30 | Run 31 | Run 32 | Run 33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 175 | 0.547 | 0.739 | 0.698 | **0.709** | 0.677 | 0.708 | 0.692 | 0.693 | 0.705 |
| Easy (≥7 dB) | 72 | 0.697 | 0.835 | 0.814 | **0.821** | 0.799 | **0.821** | 0.810 | 0.815 | **0.821** |
| Medium (0–7 dB) | 57 | 0.531 | 0.775 | 0.717 | **0.725** | 0.690 | 0.724 | 0.711 | 0.712 | 0.723 |
| Hard (<0 dB) | 46 | 0.332 | 0.544 | 0.493 | **0.514** | 0.470 | 0.512 | 0.482 | 0.481 | 0.500 |
| BUS | 43 | 0.706 | 0.849 | 0.821 | **0.827** | 0.801 | **0.827** | 0.812 | 0.816 | 0.827 |
| CAF | 44 | 0.493 | 0.706 | 0.658 | **0.672** | 0.638 | 0.671 | 0.656 | 0.657 | 0.665 |
| PED | 50 | 0.481 | 0.678 | 0.643 | 0.653 | 0.623 | **0.656** | 0.633 | 0.637 | 0.645 |
| STR | 38 | 0.516 | 0.733 | 0.676 | 0.693 | 0.654 | 0.686 | 0.674 | 0.671 | **0.690** |

### Test-set takeaways

- **SI-SDR:** Run 28 (lr 1e-4, 50 epochs/stage) achieves the best overall score at 12.420 dB, slightly above the pretrained model (12.351 dB). This is a gain of 0.069 dB. Run 30 is very close at 12.384 dB.
- **PESQ:** Run 32 (lr 5e-6, 10 epochs/stage) achieves the best from-scratch score at 1.837. However, it remains below the pretrained model (1.852).
- **ESTOI:** Run 28 achieves the best from-scratch score at 0.709, but remains below the pretrained model (0.739).
- **Overall comparison:** Run 28 is the strongest from-scratch Model CL configuration on the test set when considering SI-SDR and ESTOI. Run 32 performs best on PESQ. The pretrained model remains stronger on PESQ and ESTOI.
- **Consistency across conditions:** Run 28 performs particularly well on medium and hard clips, achieving the best from-scratch SI-SDR and ESTOI in both categories. This suggests that its improvements are not limited to easy clips.
- **Run 28 vs. Run 30:** Their overall SI-SDR scores differ by only 0.036 dB (12.420 vs. 12.384). Their ESTOI scores are also almost identical (0.709 vs. 0.708). The test results therefore confirm that the two configurations perform very similarly.
- **Caveat:** These are test-set results from one evaluation per configuration. The test set should not be used to select hyperparameters or repeatedly optimize configurations. The validation set remains the appropriate dataset for model selection.