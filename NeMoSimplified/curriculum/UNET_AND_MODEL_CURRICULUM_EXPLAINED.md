# How the NCSN++ U-Net & Model Curriculum Work (Short Guide)

Everything you actually need to know about the predictive U-Net and `curriculum/model_curriculum.py`.

---

## 1. Big Picture
```text
Noisy audio (16 kHz) ──► STFT (2D spectrogram: real + imag)
                     ──► NCSN++ U-Net  ◄── Model Curriculum acts here
                     ──► iSTFT ──► Clean audio estimate (MSE loss)
```

---

## 2. How the NCSN++ U-Net Is Built
- The U-Net has **4 resolutions** (full, 1/2, 1/4, 1/8), with **3 ResNet blocks per resolution** going **down** (`input_blocks`) and **3** going **up** (`output_blocks`).
- Each active down block saves its output in `history` and sends it as a **skip connection** to the matching up block (`(hidden + residual) / sqrt(2)`).
- **Channel sizes (`128 ↔ 256`):**
  - Going **down** (at Res 1): only the **1st block** changes channels (`128 → 256`). Blocks 2 and 3 keep `256 → 256`.
  - Going **up** (at Res 1): only the **last block** changes channels back (`256 → 128`). The earlier blocks keep `256 → 256`.

---

## 3. What Model Curriculum (`K = 1 → 2 → 3`) Does
All 3 blocks per resolution are created at initialization—we never rebuild the network. Instead, `model_curriculum.py` replaces `ncsnpp.forward` to run only **`K` blocks per resolution** (increasing `K` every `MODEL_CURRICULUM_STAGE_EPOCHS` epochs):

- **Down path:** run the **first `K`** blocks of each resolution (`[0]`, then `[0, 1]`, then `[0, 1, 2]`).
- **Up path:** run the **last `K`** blocks of each resolution (`[2]`, then `[1, 2]`, then `[0, 1, 2]`).

```text
K = 1:   Down [B0 (128→256)] ──skip──► Up [U2 (256→128)]      (B1, B2, U0, U1 skipped)
K = 2:   Down [B0] → [B1]    ──skips─► Up [U1] → [U2]         (B2, U0 skipped)
K = 3:   Down [B0]→[B1]→[B2] ──skips─► Up [U0]→[U1]→[U2]      (identical to original NeMo)
```

Why this never breaks shapes:
- The channel-changing blocks (`B0` down and `U2` up) are **always active from `K = 1`**.
- Down saves `K` skip tensors per level and up runs `K` blocks per level, so skip connections always match 1-to-1.
- Skipped blocks are completely bypassed and receive **zero gradient** until unlocked.

---

## 4. Why Untrained Blocks Don't Add Rubbish When Unlocked
Inside NCSN++ (`ResnetBlockBigGANPlusPlus`), every block computes:

```text
output = (x + h) / sqrt(2)
```

where `x` is the skip input and `h` is the conv branch.
- When training **from scratch**, every newly unlocked block (`B1, B2, U1, U0`) has `in_ch == out_ch`, and NeMo initializes the last conv of `h` with **`init_scale = 1e-5`** (bias `0`).
- So on the first step a new block turns on, `h ≈ 0`, meaning:
  $$\text{output} \approx \frac{x}{\sqrt{2}} \approx 0.707\,x$$
- It acts as a **near pass-through** (not random noise), preserving what earlier blocks learned while gradients start training the new block smoothly.

---

## 5. Two Important Catches to Remember
1. **Fine-tuning vs. from scratch:** In pretrained `predictive.nemo`, blocks 2 & 3 are *already trained* (not `1e-5`). Skipping them at `K = 1` breaks co-adapted weights—that's why Model CL hurts fine-tuning (`12.77` vs `13.15 dB`) and works best **from scratch**.
2. **Evaluation depth:** If a run's best checkpoint was saved at `K = 1` or `K = 2`, evaluate it with `evaluate_model_CL.py` using `@1` or `@2` (running plain `evaluate.py` forces `K = 3` through untrained blocks).
