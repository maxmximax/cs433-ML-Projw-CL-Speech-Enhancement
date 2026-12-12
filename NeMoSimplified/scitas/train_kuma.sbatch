#!/bin/bash
# Train the CR model on one Kuma L40S (48 GB). Wraps train_gnoto.sh, so every variable it
# reads works here too (BATCH, WORKERS, EPOCHS, LR, PATIENCE, SEED, EXP_DIR, CKPT,
# CURRICULUM, STAGE_EPOCHS, MODEL_CURRICULUM*).
#
# Usage, from NeMoSimplified/ (sbatch passes your current environment to the job):
#   mkdir -p slurm_logs   # logs go to NeMoSimplified/slurm_logs/<job-name>-<id>.out
#   EXP_DIR=~/experiments/scratch_baseline EPOCHS=1000 PATIENCE=100 \
#     sbatch --job-name=scratch_baseline scitas/train_kuma.sbatch ~/data/pvqd_enh_chime scratch
#
# Smoke test (1 epoch). Course QOS "academic": max 3 days, 4 GPUs per user at once.
#   EXP_DIR=~/experiments/smoke EPOCHS=1 sbatch --time=00:45:00 \
#     --job-name=smoke scitas/train_kuma.sbatch ~/data/pvqd_enh_chime scratch
#
#SBATCH --partition=l40s   # course QOS "academic" is denied on h100
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G   # keep <= ~5.9 GB per CPU core
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.out
set -euo pipefail

module load gcc python
source "${VENV:-$HOME/venvs/se}/bin/activate"

cd "${SLURM_SUBMIT_DIR:-$PWD}"   # NeMoSimplified/
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('cuda ok:', torch.cuda.get_device_name(0))"
env | grep -E '^(BATCH|WORKERS|EPOCHS|LR|PATIENCE|SEED|EXP_DIR|CKPT|CURRICULUM|STAGE_EPOCHS|MODEL_CURRICULUM.*)=' | sort || true

export WORKERS=${WORKERS:-6}
if [[ ${1:-} == --evaluate-holdout ]]; then
    shift
    bash scitas/holdout_kuma.sh --evaluate "$@"
else
    bash train_gnoto.sh "$@"
fi
echo "finished $(date)"
