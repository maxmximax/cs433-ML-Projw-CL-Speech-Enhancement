# Curriculum sampler

Trains the model on easy clips first and adds harder ones later (or the reverse). Only the order and choice of training clips change. The model, loss, optimizer, validation set and number of training steps stay exactly the same as in a normal run.

## Difficulty = SNR

| Level | SNR | Train clips |
|---|---|---|
| Easy | ≥ 7 dB | 509 |
| Medium | 0 to 7 dB | 465 |
| Hard | < 0 dB | 436 |

The SNR comes from the `snr` field of each line in `dataset_train.json`. A clip at exactly 7.0 dB is easy, exactly 0.0 dB is medium.

## Schedule (default: 10 epochs per stage)

| Epochs | `easy_first` | `hard_first` |
|---|---|---|
| 0–9 | easy | hard |
| 10–19 | easy + medium | hard + medium |
| 20+ | everything | everything |

Each epoch always has 1,410 clips, the full train size. While only part of the data is unlocked, those clips are repeated (each one 2–3 times per epoch) to fill it. From epoch 20 on, it behaves exactly like normal shuffled training.

## Run it on GNoto

Follow `../GNOTO.md` for the setup first. Then, from `NeMoSimplified/` with the venv active:

```bash
git pull                     # never while a run started from train_gnoto.sh is still going
export BATCH=1 EPOCHS=30 CKPT=$PWD/predictive.nemo
export CURRICULUM=easy_first EXP_DIR=/home/experiments/easy_first
nohup bash train_gnoto.sh /home/data/pvqd_enh_chime finetune > /home/easy_first.log 2>&1 &
```

For the other runs, change only these two lines:

| Run | `CURRICULUM` | `EXP_DIR` |
|---|---|---|
| Baseline (no curriculum) | leave unset, or `unset CURRICULUM` | `/home/experiments/baseline` |
| Easy first | `easy_first` | `/home/experiments/easy_first` |
| Hard first | `hard_first` | `/home/experiments/hard_first` |

The settings, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `CURRICULUM` | unset (off) | `easy_first` or `hard_first` |
| `STAGE_EPOCHS` | 10 | Epochs before the next level unlocks |

## Check that it works

```bash
grep "\[curriculum\]" /home/easy_first.log
```

You should see one line per epoch, with the unlocked levels growing (shown here: epochs 0, 10, 20):

```
[curriculum] epoch 0: levels [0] unlocked, 509 clips
[curriculum] epoch 10: levels [0, 1] unlocked, 974 clips
[curriculum] epoch 20: levels [0, 1, 2] unlocked, 1410 clips
```

Levels: 0 = easy, 1 = medium, 2 = hard. No `[curriculum]` lines means the curriculum is off.

**If every line says `epoch 0`**, the sampler never gets the epoch number and the run trains on the first stage only. This happened with `strategy: ddp` (set in `predictive.yaml`): Lightning wraps custom samplers in its own distributed sampler. `train_gnoto.sh` turns that off (`trainer.use_distributed_sampler=false`) whenever `CURRICULUM` is set. If you launch training another way, pass that setting yourself.

Quick test before a long run (3 epochs, about 15 min, one stage per epoch):

```bash
CURRICULUM=easy_first STAGE_EPOCHS=1 EPOCHS=3 BATCH=1 CKPT=$PWD/predictive.nemo EXP_DIR=/home/experiments/cl_test bash train_gnoto.sh /home/data/pvqd_enh_chime finetune
```

## Rules for a fair comparison

- Same `EPOCHS`, `BATCH` and `CKPT` for every run. Only `CURRICULUM` changes.
- A new `EXP_DIR` for every run. A run with an existing checkpoint in its folder resumes it instead of starting over.
- Compare runs with `python show_results.py /home/experiments/<run>`.

## Try it without a GPU

From `NeMoSimplified/`, on any machine with the dataset:

```bash
python -m curriculum.difficulty ../data/pvqd_enh_chime/dataset_train.json   # counts per level
python -m curriculum.sampler ../data/pvqd_enh_chime/dataset_train.json      # clip mix at epochs 0, 10, 20
```

## How it works (files)

| File | Role |
|---|---|
| `difficulty.py` | `snr_to_level()` turns an SNR into 0/1/2. `load_levels()` returns one level per manifest line, in order. Change the thresholds here. |
| `sampler.py` | `CurriculumSampler` hands the DataLoader the clip indices for each epoch. Lightning calls its `set_epoch()` at the start of every epoch. |
| `nemo/collections/audio/models/audio_to_audio.py` | In `_setup_dataloader_from_config`, builds the sampler when `curriculum` is set. Train set only. |
| `examples/audio/conf/predictive.yaml` | `train_ds.curriculum`, `curriculum_epochs_per_stage`, `curriculum_seed` (defaults: off, 10, 0). |
| `train_gnoto.sh` | Passes `CURRICULUM` and `STAGE_EPOCHS` to the config. |
