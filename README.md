# Curriculum learning for pathological speech enhancement

CS-433 Machine Learning, EPFL, Project 2 (ML4Science, hosted by Idiap).
Team: Nikita Karpachev, Gauthier Doupeux, Maxime Riesen.
Mentors: Mingchi Hou (Idiap, hosting lab), Ananya Gupta (EPFL, course TA).

We test whether curriculum learning helps a pretrained speech enhancement model (a complex spectral regression NCSN++ U-Net, "CR") adapt to speakers with voice disorders. We compare:

- **Data curriculum:** the order of the training clips changes, with clips ranked by input SNR (`easy_first`, `hard_first`) against shuffled training (`baseline`).
- **Model curriculum:** the number of active residual blocks grows during training (`MODEL_CURRICULUM=progressive`).

Main result (test set, 175 clips from 30 unseen speakers): fine-tuning on PVQD raises SI-SDR from 12.35 to 14.10 dB and narrows the healthy/pathological gap from 3.65 to 1.92 dB, while ordering the clips by SNR brings no overall gain: easy-first minus shuffled is +0.004 dB (95% CI [-0.036, 0.046]), and hard-first is slightly lower. Full numbers are in [`RESULTS.md`](RESULTS.md) and [`RESULTS_MODEL_CL.md`](RESULTS_MODEL_CL.md).

## Repository layout

```
RESULTS.md                    every run: settings, folders, val/test scores, analyses
RESULTS_MODEL_CL.md           model-curriculum and combined-curriculum runs
results/                      per-clip test and validation scores behind the tables (start with results/README.md)
requirements.txt              package versions we ran
NeMoSimplified/               trimmed fork of NVIDIA NeMo (audio collection) supplied by the hosting lab
  train_gnoto.sh              training launcher (any machine with 1 GPU); all settings via env vars
  scitas/setup_kuma.sh        one-time environment setup on EPFL SCITAS Kuma
  scitas/train_kuma.sbatch    SLURM wrapper around train_gnoto.sh (Kuma, L40S)
  scitas/holdout_kuma.sh      leave-one-noise-out experiment (4 splits x 3 schedules + evaluation)
  preprocessing/make_manifests.py   speaker-disjoint train/val/test manifests (+ SNR level, noise holdout)
  curriculum/                 our code
    difficulty.py             SNR -> easy / medium / hard
    sampler.py                CurriculumSampler (easy_first / hard_first), README.md explains it
    model_curriculum*.py      progressive-depth curriculum (README_model_curriculum.md, UNET_AND_MODEL_CURRICULUM_EXPLAINED.md)
    speakers.py               healthy / pathological / unknown groups from PVQD Demographics.xlsx
  evaluate.py                 scores models on a manifest: overall, per speaker group, SNR level, noise type
  evaluate_model_CL.py        same, plus evaluation of a checkpoint at a reduced depth (name=path@K)
  score_noisy.py              scores of the unprocessed noisy input
  show_results.py             per-epoch validation table of a run
  examples/audio/audio_to_audio_train.py  training entry point (NeMo + our curriculum hooks)
  examples/audio/conf/predictive.yaml     model and training config
```
Files we inherited but did not use in our pipeline: `slurm_*.sh`, `examples/audio/audio_to_audio_train_scratch.py`, `examples/audio/audio_to_audio_eval.py`, `examples/audio/process_audio.py`, `preprocessing/create_data_noisetype_name.py` (the hosting lab's data generation, with paths on their cluster).

## Data and pretrained model (not in this repository)

| What | Where it comes from | Where it goes |
|---|---|---|
| `pvqd_enh_chime/`: 1,763 clean/noisy pairs, PVQD speech mixed with CHiME-3 noise (BUS, CAF, PED, STR) at SNR in [-6, 14] dB, 16 kHz, plus `Ratings Spreadsheets/Demographics.xlsx` | supplied by the hosting lab (Idiap); built from PVQD [1] and CHiME-3 [2] | any folder, e.g. `data/pvqd_enh_chime/` |
| `predictive.nemo`: CR model pretrained on WSJ0 + CHiME-3 [3] | supplied by the hosting lab | `NeMoSimplified/predictive.nemo` |

## Setup

Tested on SCITAS Kuma (Python 3.11.7, one L40S, CUDA 12.6) and on GNoto (Python 3.13).

```bash
cd NeMoSimplified
# Kuma: creates ~/venvs/se and writes the manifests
bash scitas/setup_kuma.sh /path/to/pvqd_enh_chime
# Any other machine:
python -m venv ~/venvs/se && source ~/venvs/se/bin/activate
pip install torch==2.9.1 torchaudio==2.9.1   # pick the CUDA build that matches your driver
pip install -r ../requirements.txt            # versions we ran; GNoto (Python 3.13): requirements-gnoto.txt
python preprocessing/make_manifests.py /path/to/pvqd_enh_chime
```
`requirements.txt` (repo root) pins the packages we use to the versions we ran; `requirements-lock.txt` is the full `pip freeze` of that environment on Kuma.
`make_manifests.py` uses seed 0 and splits by speaker: 236 / 30 / 30 speakers, 1,410 / 178 / 175 clips. We checked that it reproduces our split exactly.

## Reproducing the results

All commands run from `NeMoSimplified/` with the venv active. `DATA` holds the manifests, `CKPT` is the pretrained model, `RUNS` collects the experiment folders. Every run needs its own `EXP_DIR` (an existing folder is resumed, not restarted).

```bash
DATA=/path/to/pvqd_enh_chime; CKPT=$PWD/predictive.nemo; RUNS=~/experiments
```

On Kuma, replace `bash train_gnoto.sh` with `sbatch --job-name=<name> scitas/train_kuma.sbatch` (same arguments and variables; create `slurm_logs/` first).

**1. Fine-tuning, shuffled vs easy-first vs hard-first** (Table I of the report; RESULTS.md runs 5-6, 14-17, 22-23)
```bash
for SEED in 1 2; do   # the third run of shuffled/easy-first had SEED unset (runs 5, 6)
  CKPT=$CKPT BATCH=1 EPOCHS=30 LR=1e-5 PATIENCE=20 SEED=$SEED EXP_DIR=$RUNS/ft_baseline_s$SEED bash train_gnoto.sh $DATA finetune
  for CL in easy_first hard_first; do
    CKPT=$CKPT BATCH=1 EPOCHS=30 LR=1e-5 PATIENCE=20 SEED=$SEED CURRICULUM=$CL STAGE_EPOCHS=3 \
      EXP_DIR=$RUNS/ft_${CL}_s$SEED bash train_gnoto.sh $DATA finetune
  done
done
```
Learning-rate sweep (runs 10-13, 18-21, 24-25): same commands with `LR=3e-6` or `LR=3e-5`.

**2. Training from scratch** (runs 7, 9, 26)
```bash
BATCH=1 EPOCHS=1000 LR=1e-4 PATIENCE=100 EXP_DIR=$RUNS/scratch_baseline bash train_gnoto.sh $DATA scratch
BATCH=1 EPOCHS=1000 LR=1e-4 PATIENCE=100 CURRICULUM=easy_first STAGE_EPOCHS=20 EXP_DIR=$RUNS/scratch_easy_first bash train_gnoto.sh $DATA scratch
BATCH=1 EPOCHS=1000 LR=1e-4 PATIENCE=100 CURRICULUM=hard_first STAGE_EPOCHS=20 EXP_DIR=$RUNS/scratch_hard_first bash train_gnoto.sh $DATA scratch
```

**3. Model curriculum and combined curriculum** (Table I & Table III of the report; `RESULTS_MODEL_CL.md` runs 27-41; see `curriculum/README_model_curriculum.md`). Note that `MODEL_CURRICULUM_STAGE_EPOCHS` sets the model-depth stage length (default 10), while `STAGE_EPOCHS` only affects the data curriculum:
```bash
# Progressive depth alone (from scratch, E_s in {10, 20, 50}; use PATIENCE=150 for E_s=50)
BATCH=1 EPOCHS=500 LR=1e-4 PATIENCE=100 SEED=0 MODEL_CURRICULUM=progressive MODEL_CURRICULUM_STAGE_EPOCHS=10 \
  EXP_DIR=$RUNS/model_cl_st10 bash train_gnoto.sh $DATA scratch

# Combined Model CL + Data CL (synchronized E_s=10, 3 seeds: runs 39-41)
for SEED in 0 1 2; do
  BATCH=1 EPOCHS=500 LR=1e-4 PATIENCE=100 SEED=$SEED CURRICULUM=easy_first STAGE_EPOCHS=10 \
    MODEL_CURRICULUM=progressive MODEL_CURRICULUM_STAGE_EPOCHS=10 \
    EXP_DIR=$RUNS/combined_cl_easy_st10_s$SEED bash train_gnoto.sh $DATA scratch
done

# Evaluate at each checkpoint's active depth @K (or @1,2,3 for depth ablation)
python evaluate_model_CL.py $DATA/dataset_test.json \
  comb_s0=$RUNS/combined_cl_easy_st10_s0@3 --arch $CKPT --csv $RUNS/eval_model_cl_test.csv
```

**4. Leave-one-noise-out** (Table II; 4 splits x 3 schedules, then evaluation of each split)
```bash
bash scitas/holdout_kuma.sh $DATA $RUNS/holdout          # Kuma only, submits the jobs
```

**5. Test-set evaluation** (overall, per speaker group, per SNR level, per noise type; per-clip CSV)
```bash
python evaluate.py $DATA/dataset_test.json pretrained=$CKPT \
  baseline=$RUNS/ft_baseline_s1 easy_first=$RUNS/ft_easy_first_s1 hard_first=$RUNS/ft_hard_first_s1 \
  --arch $CKPT --csv $RUNS/eval_test.csv --demographics "$DATA/Ratings Spreadsheets/Demographics.xlsx"
python score_noisy.py $DATA/dataset_test.json        # noisy-input reference
```
The per-clip scores of our own runs are in `results/` (see `results/README.md`).
Speaker-level confidence intervals for the healthy/pathological gap (resamples speakers, not clips; seeds are averaged per clip):
```bash
python group_gap.py "$DATA/Ratings Spreadsheets/Demographics.xlsx" $RUNS/eval_test.csv \
  --pair pretrained,baseline --pair easy_first,baseline   # --metric pesq / estoi for the other metrics; --avg NAME=REGEX merges seeds
```
Fig. 1 of the report (SI-SDR gain of healthy and pathological speakers per model), from our per-clip scores:
```bash
python plot_gap.py "$DATA/Ratings Spreadsheets/Demographics.xlsx" ../results/eval_test_final.csv \
  ../results/eval_test_hard_first.csv -o fig_gap.pdf
```

Runtime on one L40S at batch size 1: about 1.5 min per epoch, so a 30-epoch fine-tuning run takes under an hour and a from-scratch run 3 to 4 hours.

## Our changes to the supplied NeMo code

`NeMoSimplified/nemo/` is a reduced copy of NVIDIA NeMo 2.1.0rc0 (https://github.com/NVIDIA/NeMo), licensed under the Apache License 2.0 (`NeMoSimplified/LICENSE`). The hosting lab removed the parts not needed for speech enhancement. We modified five NeMo files (`collections/audio/models/enhancement.py` and `audio_to_audio.py`, `collections/asr/parts/preprocessing/feature_loader.py` and `segment.py`, `collections/common/parts/preprocessing/collections.py`) and the training script and config in `examples/audio/`; all other NeMo files are unchanged.

- `curriculum/` (new) and two hooks in `examples/audio/audio_to_audio_train.py`: the data sampler is installed through the dataloader config (`model.train_ds.curriculum*`), the model curriculum through a Lightning callback.
- NumPy 2 / Python 3.13 compatibility fixes, `.gitignore` fix so that `nemo/collections/*/data` packages are tracked, removal of a duplicated forward pass in `training_step`. The details are in `NeMoSimplified/GNOTO.md`.
- File paths that pointed to the hosting lab's cluster are replaced by `[YOUR_FILEPATH]` (in `examples/audio/*.py`, `examples/audio/conf/predictive.yaml`, `preprocessing/create_data_noisetype_name.py` and `preprocessing/slurm_create_data.sh`). Our training scripts pass the checkpoint path on the command line, so reproducing the results needs no change. To rebuild the dataset with `create_data_noisetype_name.py`, set these paths to your own copies of PVQD and CHiME-3.

## References

[1] P. R. Walden, "Perceptual Voice Qualities Database (PVQD): Database Characteristics", Journal of Voice, 2022.
[2] J. Barker, R. Marxer, E. Vincent, S. Watanabe, "The third CHiME speech separation and recognition challenge", ASRU 2015.
[3] M. Hou, A. Jukić, I. Kodrasi, "Generalizability of predictive and generative speech enhancement models to pathological speakers", arXiv:2509.18890, 2025.
[4] NVIDIA NeMo, https://github.com/NVIDIA/NeMo (Apache 2.0).
