#!/bin/bash

# Usage: bash scitas/holdout_kuma.sh DATA_ROOT NEW_RUN_DIR [BUS CAF PED STR]
# DATA_ROOT must contain the paired PVQD audio with BUS, CAF, PED and STR noise.
# If the initial BUS evaluation submission failed, set BUS_TRAIN_JOBS=id:id:id
# and pass the existing run directory to reuse those three training jobs.
set -eo pipefail

if [[ ${1:-} == --evaluate ]]; then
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
if [[ $# -lt 2 ]]; then
    echo "Usage: bash $0 DATA_ROOT NEW_RUN_DIR [NOISE ...]" >&2
    exit 1
fi

data_root=$(realpath -e "$1")
runs=$(realpath -m "$2")
shift 2
if [[ $# == 0 ]]; then
    set -- BUS CAF PED STR
fi
noises=()
for noise in "$@"; do
    case "$noise" in
        BUS|CAF|PED|STR) ;;
        *) echo "Unknown holdout noise: $noise" >&2; exit 1 ;;
    esac
    for selected in "${noises[@]}"; do
        if [[ $noise == "$selected" ]]; then
            echo "Duplicate holdout noise: $noise" >&2
            exit 1
        fi
    done
    noises+=("$noise")
done
script=$(realpath "${BASH_SOURCE[0]}")
checkpoint=$(realpath -e "${CKPT:-$(dirname "$script")/../predictive.nemo}")
cd "$(dirname "$script")/.."
mkdir -p "$(dirname "$runs")"

bus_jobs=${BUS_TRAIN_JOBS:-}
if [[ -n $bus_jobs ]]; then
    if [[ ! $bus_jobs =~ ^[0-9]+:[0-9]+:[0-9]+$ ]]; then
        echo 'BUS_TRAIN_JOBS must contain three job IDs separated by colons.' >&2
        exit 1
    fi
    for noise in "${noises[@]}"; do
        for split in train val test; do
            manifest="$runs/$noise/manifests/dataset_$split.json"
            if [[ ! -s $manifest ]]; then
                echo "Missing or empty manifest: $manifest" >&2
                exit 1
            fi
        done
    done
else
    mkdir "$runs"  # Fresh directory because the training launcher can resume old runs.
    for noise in "${noises[@]}"; do
        python preprocessing/make_manifests.py "$data_root" \
            --out-dir "$runs/$noise/manifests" --holdout-noises "$noise"
    done
fi
mkdir -p "$runs/slurm_logs"
log_path="$runs/slurm_logs/%x-%j.out"

# Match the original STR experiment. Keep model-level curriculum disabled.
export BATCH=1 EPOCHS=30 LR=1e-5 STAGE_EPOCHS=3 PATIENCE=20 SEED=0
export CKPT="$checkpoint" MODEL_CURRICULUM=false

for noise in "${noises[@]}"; do
    split_dir="$runs/$noise"
    dependency=afterok
    if [[ $noise == BUS && -n $bus_jobs ]]; then
        dependency+=":$bus_jobs"
    else
        for strategy in baseline easy_first hard_first; do
            curriculum="$strategy"
            if [[ $strategy == baseline ]]; then curriculum=null; fi
            job=$(EXP_DIR="$split_dir/$strategy" CURRICULUM="$curriculum" \
                sbatch --parsable --job-name="holdout_${noise}_$strategy" \
                --output="$log_path" --error="$log_path" \
                scitas/train_kuma.sbatch "$split_dir/manifests" finetune)
            job_id=${job%%;*}
            dependency+=":$job_id"
            printf '%s %s training job %s\n' "$noise" "$strategy" "$job_id"
        done
    fi
    job=$(sbatch --parsable --job-name="holdout_${noise}_eval" \
        --output="$log_path" --error="$log_path" \
        --dependency="$dependency" --kill-on-invalid-dep=yes \
        scitas/train_kuma.sbatch --evaluate-holdout "$split_dir" "$checkpoint" "$data_root")
    printf '%s evaluation job %s\n' "$noise" "${job%%;*}"
done
