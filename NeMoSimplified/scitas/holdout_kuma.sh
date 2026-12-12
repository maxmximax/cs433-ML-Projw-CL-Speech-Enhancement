#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out

# Usage: bash scitas/holdout_kuma.sh DATA_ROOT NEW_RUN_DIR
# DATA_ROOT must contain the paired PVQD audio with BUS, CAF, PED and STR noise.
set -eo pipefail

if [[ ${1:-} == --evaluate ]]; then
    module load gcc python
    source "${VENV:-$HOME/venvs/se}/bin/activate"
    set -u
    split_dir=$2
    checkpoint=$3
    data_root=$4
    python -u evaluate.py "$split_dir/manifests/dataset_test.json" \
        "baseline=$split_dir/baseline" "easy_first=$split_dir/easy_first" \
        "hard_first=$split_dir/hard_first" --arch "$checkpoint" \
        --csv "$split_dir/eval_test.csv" \
        --demographics "$data_root/Ratings Spreadsheets/Demographics.xlsx" \
        | tee "$split_dir/eval_test.txt"
    exit
fi

set -u
if [[ $# != 2 ]]; then
    echo "Usage: bash $0 DATA_ROOT NEW_RUN_DIR" >&2
    exit 1
fi

data_root=$(realpath -e "$1")
runs=$(realpath -m "$2")
script=$(realpath "${BASH_SOURCE[0]}")
checkpoint=$(realpath -e "${CKPT:-$(dirname "$script")/../predictive.nemo}")
cd "$(dirname "$script")/.."
mkdir -p slurm_logs "$(dirname "$runs")"
mkdir "$runs"  # Require a fresh directory because the training launcher can resume old runs.

for noise in BUS CAF PED STR; do
    python preprocessing/make_manifests.py "$data_root" \
        --out-dir "$runs/$noise/manifests" --holdout-noises "$noise"
done

# Match the original STR experiment. Keep model-level curriculum disabled.
export BATCH=1 EPOCHS=30 LR=1e-5 STAGE_EPOCHS=3 PATIENCE=20 SEED=0
export CKPT="$checkpoint" MODEL_CURRICULUM=false

for noise in BUS CAF PED STR; do
    split_dir="$runs/$noise"
    dependency=afterok
    for strategy in baseline easy_first hard_first; do
        curriculum="$strategy"
        if [[ $strategy == baseline ]]; then curriculum=null; fi
        job=$(EXP_DIR="$split_dir/$strategy" CURRICULUM="$curriculum" \
            sbatch --parsable --job-name="holdout_${noise}_$strategy" \
            scitas/train_kuma.sbatch "$split_dir/manifests" finetune)
        job_id=${job%%;*}
        dependency+=":$job_id"
        printf '%s %s training job %s\n' "$noise" "$strategy" "$job_id"
    done
    job=$(sbatch --parsable --job-name="holdout_${noise}_eval" \
        --dependency="$dependency" --kill-on-invalid-dep=yes \
        "$script" --evaluate "$split_dir" "$checkpoint" "$data_root")
    printf '%s evaluation job %s\n' "$noise" "${job%%;*}"
done
