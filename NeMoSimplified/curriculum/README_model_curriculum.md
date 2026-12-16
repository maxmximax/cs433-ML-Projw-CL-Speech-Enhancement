# Progressive model-complexity curriculum

Train the NCSN++ speech-enhancement model **shallow first, deeper later**.
Early epochs run only a few residual blocks per resolution. The number of
active blocks grows during training until the full network is used.

---

## 1. Idea

The predictive model uses an NCSN++ estimator, a U-Net-like network with a
downsampling path and an upsampling path joined by skip connections. With
`num_res_blocks: 3`, each resolution has 3 residual blocks.

The network is **not rebuilt**, and `num_res_blocks` in the YAML is **not
changed**. All blocks exist from the start. A forward-pass adapter chooses how
many of them actually run (`K`):

- **Input (down) path:** runs the *first* K blocks of each resolution.
- **Output (up) path:** runs the *last* K blocks of each reversed resolution,
  so skip-connection order and channel transitions are preserved.
- Downsampling, upsampling, masking and output projections always run.

Blocks that are skipped get no gradient in that stage. They are neither
deleted nor reinitialised.

### Schedule

```
K = min(start_blocks + epoch // stage_epochs, num_res_blocks)
```

Example with `num_res_blocks=3`, `start_blocks=1`, `stage_epochs=10`
(epochs are zero-based):

| Epochs | Active blocks per resolution (K) |
| --- | ---: |
| 0-9 | 1 |
| 10-19 | 2 |
| 20 onward | 3 |

**Important:** the stage length is a fixed number of epochs. It is **not**
computed from `max_epochs`, and every stage has the same length. With
1000 epochs and `stage_epochs=10`, only 20 epochs are spent on the shallow
stages and 980 at full depth.

Example for a long run: `EPOCHS=500`, `MODEL_CURRICULUM_STAGE_EPOCHS=50` gives K=1 for
epochs 0-49, K=2 for 50-99 and K=3 for 100+.

For a short intuitive walkthrough of the U-Net architecture and why newly activated
blocks from scratch start near pass-through (`init_scale=1e-5`), see
[`UNET_AND_MODEL_CURRICULUM_EXPLAINED.md`](UNET_AND_MODEL_CURRICULUM_EXPLAINED.md).

---

## 2. Files

| File | Role |
| --- | --- |
| `curriculum/model_curriculum.py` | Forward-pass adapter and helpers. |
| `curriculum/model_curriculum_callback.py` | Lightning callback. Decides when to increase K, at epoch boundaries. |
| `examples/audio/audio_to_audio_train.py` | Training entry point (attaches the callback and enables DDP `find_unused_parameters=True`). |
| `evaluate_model_CL.py` | Evaluation script supporting depth selection (`name=path@K` or `@1,2,3`). |
| `train_gnoto.sh` / `scitas/train_kuma.sbatch` | Launchers for GNoto and SCITAS Kuma. |

No NVIDIA NeMo source file needs to be edited.

How it works:

- `callback_from_environment()` returns a callback only if `MODEL_CURRICULUM`
  is `progressive`, `1`, `true` or `yes`. Otherwise it returns `None`.
- `main()` in `audio_to_audio_train.py` appends that callback to the trainer
  callbacks.
- The callback sets K at the start of fit, at the start of every training
  epoch and before every validation run.
- K is derived from `trainer.current_epoch`, so resuming from a checkpoint
  picks the right stage.

---

## 3. Running

Activate the environment, then go to the project folder:

```bash
source /home/venvs/se/bin/activate
cd /home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified
```

`<data_dir>` must contain `dataset_train.json` and `dataset_val.json`.

### Smoke test (do this first)

Three epochs, one epoch per stage:

```bash
export MODEL_CURRICULUM=progressive
export MODEL_CURRICULUM_STAGE_EPOCHS=1
export MODEL_CURRICULUM_START_BLOCKS=1

export BATCH=1
export EPOCHS=3
export EXP_DIR=/home/experiments/model_curriculum_smoke
export CKPT=$PWD/predictive.nemo

bash train_gnoto.sh /home/data/pvqd_enh_chime finetune
```

Expected log:

```text
[model-curriculum] epoch=0: active_res_blocks=1/3
[model-curriculum] epoch=1: active_res_blocks=2/3
[model-curriculum] epoch=2: active_res_blocks=3/3
```

### Normal run (fine-tuning)

```bash
export MODEL_CURRICULUM=progressive
export MODEL_CURRICULUM_STAGE_EPOCHS=10
export MODEL_CURRICULUM_START_BLOCKS=1

export BATCH=1
export EPOCHS=30
export EXP_DIR=/home/experiments/model_curriculum_30epochs
export CKPT=$PWD/predictive.nemo

nohup bash train_gnoto.sh /home/data/pvqd_enh_chime finetune \
  > /home/model_curriculum_30epochs.log 2>&1 &
```

### From scratch (recommended; Model CL alone)

```bash
export MODEL_CURRICULUM=progressive
export MODEL_CURRICULUM_STAGE_EPOCHS=10
export MODEL_CURRICULUM_START_BLOCKS=1
export BATCH=1 LR=1e-4 EPOCHS=500 PATIENCE=100 SEED=0
export EXP_DIR=~/experiments/model_cl_st10_lr1e-4

bash train_gnoto.sh /path/to/pvqd_enh_chime scratch
```

### Combined Model CL + Data CL (`easy_first`, synchronized `E_s=10`)

```bash
export MODEL_CURRICULUM=progressive MODEL_CURRICULUM_STAGE_EPOCHS=10 MODEL_CURRICULUM_START_BLOCKS=1
export CURRICULUM=easy_first STAGE_EPOCHS=10
export BATCH=1 LR=1e-4 EPOCHS=500 PATIENCE=100 SEED=0
export EXP_DIR=~/experiments/combined_cl_easy_st10_lr1e-4_s0

bash train_gnoto.sh /path/to/pvqd_enh_chime scratch
```

### Evaluating at specific depths (`@K`)

If a run's best checkpoint was saved before `K=3` unlocked (e.g., at `K=1` or `K=2`), evaluate it with `evaluate_model_CL.py` at its matching active depth `@K`:

```bash
python evaluate_model_CL.py /path/to/pvqd_enh_chime/dataset_test.json \
  comb_cl=~/experiments/combined_cl_easy_st10_lr1e-4_s0@3 \
  st50_k1=~/experiments/model_cl_run2New_st50_lr1e-4_s0@1 \
  ablation=~/experiments/model_cl_st10_lr1e-4@1,2,3
```

### Baseline (original full-depth model)

```bash
unset MODEL_CURRICULUM
```

On SCITAS Kuma, replace `bash train_gnoto.sh` with `sbatch --job-name=<name> scitas/train_kuma.sbatch`. Follow a detached run with `tail -f <logfile>`.

---

## 4. Good to know

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_CURRICULUM` | unset (off) | `progressive` enables it. |
| `MODEL_CURRICULUM_STAGE_EPOCHS` | `10` | Epochs spent at each depth. |
| `MODEL_CURRICULUM_START_BLOCKS` | `1` | K at epoch 0. |

- **Fresh `EXP_DIR` per experiment.** Never reuse a baseline folder.
  `train_gnoto.sh` resumes automatically from an existing run of the same name.
- **Learning rate.** `train_gnoto.sh` does not set it, so `optim.lr` from
  `predictive.yaml` is used. Check it with
  `grep -n -A6 "optim:" examples/audio/conf/predictive.yaml`.
- **Two different curricula.** `MODEL_CURRICULUM*` controls model depth.
  `CURRICULUM` / `STAGE_EPOCHS` in `train_gnoto.sh` control the data sampler.
  They are independent.
- **DDP.** With several GPUs, `find_unused_parameters=True` is needed because
  some blocks are unused in early stages (handled automatically in `audio_to_audio_train.py`).
- **Fine-tuning vs. from scratch.** Progressive depth degrades fine-tuning because
  pretrained blocks in `predictive.nemo` are already co-adapted at full depth; use it
  when training from scratch.

---
