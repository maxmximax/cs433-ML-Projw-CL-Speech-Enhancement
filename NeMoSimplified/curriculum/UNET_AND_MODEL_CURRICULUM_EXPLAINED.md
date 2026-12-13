# How NeMo's Predictive U-Net (NCSN++) Works — and Is Model Curriculum Correct?

This guide explains:
1. How the full predictive speech enhancement model works end-to-end.
2. How the **NCSN++ U-Net** is wired (resolutions, channels, residual blocks, skip connections).
3. What **your Model Curriculum** (`curriculum/model_curriculum.py`) actually executes at `K = 1, 2, 3`.
4. **The big question:** *When we switch from `K=1` to `K=2` or `K=3`, do the untrained blocks add random rubbish?* (Spoiler: **No — and here is the exact math from NeMo's code showing why.**)

---

## 1. End-to-End Pipeline (`PredictiveAudioToAudioModel`)

From `examples/audio/conf/predictive.yaml` and `nemo/collections/audio/models/enhancement.py`:

```text
Noisy waveform (16 kHz, 1 channel)
   │
   ▼  Normalize to 0 dBFS
   ▼  Encoder: AudioToSpectrogram (STFT, fft=510, hop=128, power=0.5, scale=0.33)
Complex spectrogram: shape (B, 1, F=256, T)
   │
   ▼  Stack real & imaginary parts → 2 real channels: (B, 2, F=256, T)
   ▼  NCSN++ U-Net  ◄── THIS IS WHERE MODEL CURRICULUM OPERATES
Output feature map: (B, 2, F=256, T)
   │
   ▼  1x1 Conv output_projection → recombine into complex spectrogram (B, 1, 256, T)
   ▼  Decoder: SpectrogramToAudio (iSTFT)
Clean waveform estimate (16 kHz)
   │
   ▼  Loss: Time-domain MSE between estimated waveform and clean target waveform
```

Everything inside the U-Net operates on a **2D time–frequency "image"** `(Batch, Channels, Freq, Time)`.

---

## 2. Architecture of the NCSN++ U-Net

In `nemo/collections/audio/parts/submodules/ncsnpp.py` (`NoiseConditionalScoreNetworkPlusPlus`) with `predictive.yaml` (`num_res_blocks: 3`, defaults `num_resolutions: 4`, `channels: (128, 128, 256, 256, 256)`):

### High-level topology (4 resolutions)

```text
Row 1 (Input Pyramid):   Img (1x) ──down──► Img (1/2) ──down──► Img (1/4) ──down──► Img (1/8)
                            │ 1x1 conv         │ 1x1 conv          │ 1x1 conv          │ 1x1 conv
                            ▼ (128 ch)         ▼ (128 ch)          ▼ (256 ch)          ▼ (256 ch)
Row 2 (Down Path):      [Res 0: 3 blocks] ─► [Res 1: 3 blocks] ─► [Res 2: 3 blocks] ─► [Res 3: 3 blocks]
                            │ │ │              │ │ │               │ │ │               │ │ │
                            ▼ ▼ ▼ (skips)      ▼ ▼ ▼ (skips)       ▼ ▼ ▼ (skips)       ▼ ▼ ▼ (skips)
Row 3 (Up Path):        [Res 0: 3 blocks] ◄─ [Res 1: 3 blocks] ◄─ [Res 2: 3 blocks] ◄─ [Res 3: 3 blocks]
                            │                  │                   │                   │
                            ▼ 1x1 conv         ▼ 1x1 conv          ▼ 1x1 conv          ▼ 1x1 conv
Row 4 (Projections):     Out_0 (1x)  +  upsample(Out_1)  +  upsample(Out_2)  +  upsample(Out_3)  =  Final Output
```

Key things to notice:
- **4 resolutions:** full (`256 × T`), half (`128 × T/2`), quarter (`64 × T/4`), eighth (`32 × T/8`).
- **Multi-scale input & output:** The input spectrogram is injected at *every* resolution (`input_pyramid`), and *every* resolution projects a partial output image (`projection_blocks`) that is upsampled and summed at the end.
- **24 ResNet blocks total:**
  - `self.input_blocks`: flat list of **12 blocks** (3 per resolution × 4 resolutions, shallow → deep).
  - `self.output_blocks`: flat list of **12 blocks** (3 per resolution × 4 resolutions, deep → shallow).
- **Skip connections (`history`):** Every single block in the down path appends its output to `history`. In the up path, `reversed(history)` is zipped 1-to-1 with `output_blocks`, adding each skip tensor via `(hidden + residual) / sqrt(2)`.

### Exact channel map of all 24 blocks (`ncsnpp.py`, lines 203–213)

Look closely at **where** the channel count changes (`128 ↔ 256`):

#### Down path (`self.input_blocks`, shallow → deep)

| Resolution | Spatial size | Block `0` (active if `K ≥ 1`) | Block `1` (active if `K ≥ 2`) | Block `2` (active if `K = 3`) |
|---|---|---|---|---|
| **Res 0** | `1x` | `[0]` `128 → 128` | `[1]` `128 → 128` | `[2]` `128 → 128` |
| **Res 1** | `1/2` | `[3]` **`128 → 256`** *(channel change)* | `[4]` `256 → 256` | `[5]` `256 → 256` |
| **Res 2** | `1/4` | `[6]` `256 → 256` | `[7]` `256 → 256` | `[8]` `256 → 256` |
| **Res 3** | `1/8` | `[9]` `256 → 256` | `[10]` `256 → 256` | `[11]` `256 → 256` |

#### Up path (`self.output_blocks`, deep → shallow)

| Up Group | Resolution | Slot `0` (active if `K = 3`) | Slot `1` (active if `K ≥ 2`) | Slot `2` (active if `K ≥ 1`) |
|---|---|---|---|---|
| **Group 0** | **Res 3** (`1/8`) | `[0]` `256 → 256` | `[1]` `256 → 256` | `[2]` `256 → 256` |
| **Group 1** | **Res 2** (`1/4`) | `[3]` `256 → 256` | `[4]` `256 → 256` | `[5]` `256 → 256` |
| **Group 2** | **Res 1** (`1/2`) | `[6]` `256 → 256` | `[7]` `256 → 256` | `[8]` **`256 → 128`** *(channel change)* |
| **Group 3** | **Res 0** (`1x`) | `[9]` `128 → 128` | `[10]` `128 → 128` | `[11]` `128 → 128` |

> **Crucial architectural fact:**
> - On the **down path**, the *first* block of each group (`n = 0`) handles the `128 → 256` channel change. Blocks 1 and 2 ALWAYS have `in_ch == out_ch`.
> - On the **up path**, the *last* block of each group (`slot = 2`) handles the `256 → 128` channel change. Slots 0 and 1 ALWAYS have `in_ch == out_ch`.

---

## 3. How Your Model Curriculum Works (`model_curriculum.py`)

Your implementation (`curriculum/model_curriculum.py`) keeps all 24 blocks in memory, and at each epoch runs only `K` blocks per resolution (`K ∈ {1, 2, 3}`):

- **Down path:** executes the **first `K`** blocks of every resolution (`[0]`, then `[0, 1]`, then `[0, 1, 2]`).
- **Up path:** executes the **last `K`** blocks of every group (`[2]`, then `[1, 2]`, then `[0, 1, 2]`).

Visualized at one resolution (e.g., Res 1):

```text
K = 1:   Down: [B0 (128→256)] ──skip──► Up: [U2 (256→128)]     (B1, B2, U0, U1 are completely skipped!)

K = 2:   Down: [B0 (128→256)] → [B1 (256→256)]
                     │                │
                     │       ┌────────┘ (skip)
                     │       ▼
         Up:   [U1 (256→256)] → [U2 (256→128)]                 (B2, U0 are completely skipped!)
                                      ▲
                     └────────────────┘ (skip)

K = 3:   Down: [B0] → [B1] → [B2]
                 │      │      │
         Up:   [U0] ← [U1] ← [U2]   (100% identical to original NeMo forward pass!)
```

### Is the wiring in `model_curriculum.py` bug-free?
**Yes!**
1. **Channel dimensions always match** for `K = 1, 2, 3`, because `B0` (`128→256`) and `U2` (`256→128`) are always included from `K = 1` onward.
2. **Skip connections always match in shape and count:** `K` tensors saved per resolution in `history` → `K` blocks run per resolution in `selected_output_blocks`.
3. **Projections always match:** `to_project` has 4 tensors with channels `[256, 256, 128, 128]`, matching `reversed(self.projection_blocks)` at every `K`.
4. **At `K = 3`**, `_progressive_ncsnpp_forward` executes the exact same operations in the exact same order as NeMo's original `NoiseConditionalScoreNetworkPlusPlus.forward`.

---

## 4. The Big Fear: *"Do Untrained Blocks 2 & 3 Add Rubbish?"*

Let's separate the two moments you're worried about:

### Case A: *During* stage `K = 1` (e.g., epochs 0–49)
**Data does NOT pass through Blocks 2 and 3 at all.**
In `model_curriculum.py` lines 89–93 and 106–111, the loop literally stops at `active_blocks = 1`.
So during stage `K = 1`:
- Inactive blocks are **bypassed completely** — they add *zero* noise or rubbish to the forward pass.
- They receive **no gradients** — their weights stay untouched at their initial values.

### Case B: The moment training switches `K = 1 → K = 2` (e.g., epoch 50) and `K = 2 → K = 3` (epoch 100)
*Now* data suddenly flows through Block 2 (and later Block 3), which has **never been trained yet**.
Why doesn't that inject random garbage and destroy everything Block 1 learned?

Look inside `ResnetBlockBigGANPlusPlus` (`ncsnpp.py`, lines 4919–4979):

```python
class ResnetBlockBigGANPlusPlus(torch.nn.Module):
    def init_weights_(self):
        # All conv/linear weights: Xavier uniform, bias = 0
        ...
        # FINAL conv of the residual branch is scaled by init_scale = 1e-5 !!
        torch.nn.init.xavier_uniform_(self.output_block[-1].weight, gain=1e-5)

    def forward(self, x, ...):
        h = self.input_block(x)      # GroupNorm -> Swish
        h = self.middle_conv(h)      # 3x3 Conv
        h = self.output_block(h)     # GroupNorm -> Swish -> Dropout -> 3x3 Conv (gain = 1e-5, bias = 0!)

        if x.shape != h.shape:       # False for ALL newly added blocks (in_ch == out_ch)!
            x = self.residual_projection(x)

        return (x + h) / math.sqrt(2.0)
```

Look at what that equation produces for **any untrained newly-activated block** (from scratch):
1. Every newly unlocked block (`B1`, `B2`, `U1`, `U0`) has `in_ch == out_ch`, so the skip connection `x` passes through **untouched** (no random `residual_projection`).
2. The learned branch `h` ends with a `Conv2d` whose weights are scaled by **`init_scale = 1e-5`** and biases are **`0`**. So:
   $$h \approx 10^{-5} \approx 0$$
3. Therefore, on the very first forward pass when Block 2 turns on:
   $$\text{Block}_2(x) = \frac{x + h}{\sqrt{2}} \approx \frac{x}{\sqrt{2}} \approx 0.707\,x$$

**It does NOT add random rubbish!** An untrained BigGAN++ ResNet block starts as a **near-identity pass-through** (scaled by $1/\sqrt{2}$), preserving the features Block 1 already learned and letting gradients flow cleanly into Block 2 so it can gradually learn useful refinements.

---

## 5. Honest Caveats: What *Does* Happen at Transitions?

Even though untrained blocks don't add random noise, there are **three real effects** you should understand (these are great points for your CS-433 report's analysis section!):

### 1. A small scale/skip shock at `K = 1 → 2` and `K = 2 → 3` (from scratch)
When a new block turns on:
- Because `(x + 0) / sqrt(2) = 0.707 * x`, each newly added block shrinks the tensor amplitude by $1/\sqrt{2}$ (the next ResNet block's `GroupNorm` immediately re-normalizes it, so only the `projection_blocks` and skip-connection mixing feel a mild scale shift).
- One extra skip connection per resolution is added to the upsampling loop (`hidden = (hidden + residual) / sqrt(2)`).
- **Effect in training:** You may see a brief 1–2 epoch dip or adjustment right at epoch `stage_epochs` and `2 * stage_epochs`, after which Adam quickly adapts and validation SI-SDR typically jumps higher as the new capacity kicks in.

### 2. Why Model CL hurts **fine-tuning** (`predictive.nemo`, Run 4), unlike from-scratch
In the pretrained `predictive.nemo` checkpoint, Blocks 2 and 3 are **NOT** initialized to `1e-5` — they hold large, already-trained weights that co-adapted with Block 1 during WSJ0 pretraining.
- Starting fine-tuning at `K = 1` rips out 2/3 of a converged pretrained network (causing Run 4 to drop from 11.47 dB pretrained down to 9.47 dB at epoch 0).
- Block 1 then over-adapts alone for 10 epochs; when pretrained Blocks 2 & 3 are plugged back in later, they are out of sync with the modified Block 1.
- **Takeaway:** Progressive depth curriculum is conceptually much better suited to **training from scratch** (where new blocks start near-identity at `1e-5`) than to fine-tuning a fully pretrained U-Net.

### 3. Evaluation mismatch trap (`evaluate.py` vs `evaluate_model_CL.py`)
If a from-scratch Model CL run reaches its best validation score during stage `K = 1` or `K = 2`:
- Evaluating that checkpoint with standard `evaluate.py` runs **all `K = 3` blocks**, forcing audio through the untrained blocks (which shrinks magnitudes by $1/\sqrt{2}$ per extra block and alters skip sums, degrading the score compared to what validation actually saw).
- Evaluating with `evaluate_model_CL.py` using `@K` matching the checkpoint's training depth (e.g., `run@1` or `run@2`) reproduces the true validation behavior — and `run@1,2,3` lets you measure how much each depth contributes!

---

## 6. Quick Summary

| Question | Answer |
|---|---|
| Are blocks `B0, B1, B2` sequential inside each resolution? | Yes, `B0 → B1 → B2`, and each sends a skip connection to the matching up-path block (`U2, U1, U0`). |
| During `K = 1`, does data pass through untrained `B1, B2`? | **No.** `model_curriculum.py` skips them completely. |
| When `K` increases to `2` or `3` (from scratch), do the newly active blocks add random rubbish? | **No.** All newly unlocked blocks have `in_ch == out_ch` and `init_scale = 1e-5`, so `block(x) = (x + ~0) / sqrt(2) ≈ 0.707 x` (near-identity pass-through). |
| Does `model_curriculum.py` preserve all channel transitions & skip shapes? | **Yes.** `B0` (`128→256`) and `U2` (`256→128`) are always active from `K = 1`. At `K = 3`, it is identical to NeMo's original forward pass. |
| When *is* there a mismatch? | (1) Fine-tuning a pretrained model (blocks 2–3 aren't near-zero), or (2) evaluating a `K<3` checkpoint with `K=3` instead of `evaluate_model_CL.py` with `@K`. |
