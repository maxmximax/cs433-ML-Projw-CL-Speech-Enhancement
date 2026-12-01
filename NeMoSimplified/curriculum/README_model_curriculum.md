## Progressive model-complexity curriculum

### Architecture idea

The predictive enhancement model uses an NCSN++ estimator. Its U-Net-like
core contains a downsampling path and an upsampling path connected by skip
connections. With `num_res_blocks: 3`, the core allocates three residual
blocks at each resolution.

This extension keeps the full architecture and all pretrained parameters.
It does **not** rebuild the network or change the YAML `num_res_blocks`.
Instead, an external forward-pass adapter selects a matching subset of
residual blocks on both paths. The number of executed blocks increases
during training:

| Epochs (zero-based) | Active residual blocks per resolution |
| --- | ---: |
| 0-9 | 1 |
| 10-19 | 2 |
| 20 onward | 3 |

The input path executes the first K blocks in each resolution group. The
output path executes the corresponding last K blocks in each reversed
resolution group, preserving the original skip-connection order and channel
transitions. Downsampling, upsampling, masking, and output projections remain
in place.

### Files

- `curriculum/model_curriculum.py`: external forward-pass adapter and helper
  functions.
- `curriculum/model_curriculum_callback.py`: Lightning callback that changes
  the active depth at epoch boundaries. Decides when to increase model complexity
- `audio_to_audio_integration.py`: the small change to make in your own
  training entry point.

No NVIDIA NeMo source file needs to be edited.

### How to use

```bash
source /home/venvs/se/bin/activate
cd /home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified

export MODEL_CURRICULUM=progressive
export MODEL_CURRICULUM_STAGE_EPOCHS=1
export MODEL_CURRICULUM_START_BLOCKS=1

export BATCH=1
export EPOCHS=3
export EXP_DIR=/home/experiments/model_curriculum_smoke
export CKPT=$PWD/predictive.nemo

bash train_gnoto.sh /home/data/pvqd_enh_chime finetune
```

Expected schedule log:

```text
[model-curriculum] epoch=0: active_res_blocks=1/3
[model-curriculum] epoch=1: active_res_blocks=2/3
[model-curriculum] epoch=2: active_res_blocks=3/3
```

For the normal schedule, set `MODEL_CURRICULUM_STAGE_EPOCHS=10`.
```bash
export MODEL_CURRICULUM=progressive
export MODEL_CURRICULUM_STAGE_EPOCHS=10
export MODEL_CURRICULUM_START_BLOCKS=1

export BATCH=1
export EPOCHS=30
export EXP_DIR=/home/experiments/model_curriculum_30epochs
export CKPT=$PWD/predictive.nemo
```
nohup bash train_gnoto.sh /home/data/pvqd_enh_chime finetune \
  > /home/model_curriculum_30epochs.log 2>&1 &

To run the original full-depth model, unset `MODEL_CURRICULUM`.

### Important implementation notes

- The callback derives the stage from `trainer.current_epoch`, so resuming
  from a Lightning checkpoint selects the stage corresponding to that epoch.
- All parameters remain registered and retain their pretrained weights.
  Blocks not executed in an early stage receive no gradient in that stage;
  they are not deleted or reinitialized.
- When using DDP, `find_unused_parameters=True` is enabled because some
  residual blocks are intentionally unused in early stages.
- Use a fresh `EXP_DIR` for this experiment. Do not reuse a baseline
  experiment directory.
- First validate with three short epochs and inspect the schedule logs and
  validation metrics. This extension has not been executed against your
  GNoto runtime/checkpoint; verify the smoke test before launching a long run.
