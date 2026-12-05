#!/bin/bash
# Train the CR (predictive) model on GNoto, which has no SLURM.
#
# Usage:
#   bash train_gnoto.sh <data_dir> [scratch|finetune]
#
# <data_dir> must contain dataset_train.json and dataset_val.json
# (made with preprocessing/make_manifests.py).
# finetune loads the pretrained checkpoint from $CKPT (default ~/predictive.nemo).
#
# Optional environment variables: BATCH, WORKERS, EPOCHS, LR, PATIENCE, SEED, EXP_DIR, CKPT, WANDB,
# CURRICULUM, STAGE_EPOCHS (see curriculum/README.md). Also used by scitas/train_kuma.sbatch.
set -euo pipefail

DATA=$(realpath "${1:?give the folder that holds dataset_train.json and dataset_val.json}")
MODE=${2:-scratch}
CKPT=${CKPT:-$HOME/predictive.nemo}

if [ "$MODE" = finetune ]; then
    [ -f "$CKPT" ] || { echo "Checkpoint not found: $CKPT (set CKPT=...)"; exit 1; }
    INIT="init_from_nemo_model=$CKPT"
else
    INIT="init_from_nemo_model=null"
fi

cd "$(dirname "$0")"   # NeMoSimplified/
# Python searches the script's folder (examples/audio), not the cwd, so put
# NeMoSimplified/ on the import path explicitly to find the local `nemo` package.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# strategy=ddp makes Lightning wrap custom samplers in a DistributedSampler, and then
# set_epoch never reaches CurriculumSampler. With 1 GPU we can keep our sampler as is.
if [ "${CURRICULUM:-null}" != null ]; then DIST_SAMPLER=false; else DIST_SAMPLER=true; fi

python examples/audio/audio_to_audio_train.py \
    --config-path="$PWD/examples/audio/conf" --config-name=predictive \
    model.train_ds.manifest_filepath="$DATA/dataset_train.json" \
    model.validation_ds.manifest_filepath="$DATA/dataset_val.json" \
    model.train_ds.target_key=speech_filepath \
    model.validation_ds.target_key=speech_filepath \
    model.train_ds.batch_size="${BATCH:-4}" \
    model.validation_ds.batch_size=1 \
    model.train_ds.num_workers="${WORKERS:-2}" \
    model.validation_ds.num_workers="${WORKERS:-2}" \
    model.optim.lr="${LR:-1e-4}" \
    trainer.devices=1 \
    trainer.accelerator=gpu \
    trainer.max_epochs="${EPOCHS:-200}" \
    model.train_ds.curriculum="${CURRICULUM:-null}" \
    model.train_ds.curriculum_epochs_per_stage="${STAGE_EPOCHS:-10}" \
    model.train_ds.curriculum_seed="${SEED:-0}" \
    ++seed="${SEED:-null}" \
    ++trainer.use_distributed_sampler=$DIST_SAMPLER \
    exp_manager.early_stopping_callback_params.patience="${PATIENCE:-20}" \
    exp_manager.exp_dir="${EXP_DIR:-$HOME/experiments}" \
    exp_manager.name="pred_${MODE}" \
    exp_manager.create_wandb_logger="${WANDB:-false}" \
    exp_manager.resume_if_exists=true \
    exp_manager.resume_ignore_no_checkpoint=true \
    "$INIT"
