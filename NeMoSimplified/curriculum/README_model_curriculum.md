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

Example for a long run: `EPOCHS=1000`, `STAGE_EPOCHS=100` gives K=1 for
epochs 0-99, K=2 for 100-199 and K=3 for 200-999. 100 is a starting guess,
not a tuned value.

---

## 2. Files

| File | Role |
| --- | --- |
| `curriculum/model_curriculum.py` | Forward-pass adapter and helpers. |
| `curriculum/model_curriculum_callback.py` | Lightning callback. Decides when to increase K, at epoch boundaries. |
| `audio_to_audio_integration.py` | The small change to make in your training entry point. |
| `train_gnoto.sh` | Launcher for GNoto (no SLURM). |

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

### From scratch

Same thing, but use `scratch` (the default mode, random weights, no checkpoint):

```bash
nohup bash train_gnoto.sh /home/data/pvqd_enh_chime scratch \
  > /home/model_curriculum_scratch.log 2>&1 &
```

### Baseline (original full-depth model)

```bash
unset MODEL_CURRICULUM
```

Follow a detached run with `tail -f <logfile>`.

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
  some blocks are unused in early stages.
- **Not yet verified on GNoto.** Run the smoke test and check the schedule log
  and validation metrics before launching a long run.

---
