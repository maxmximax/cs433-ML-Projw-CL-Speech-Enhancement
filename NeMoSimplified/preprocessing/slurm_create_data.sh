#!/bin/bash
#SBATCH --time 00:59:00
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --partition cpu
#SBATCH --mem=16G


#SBATCH --job-name=create_data
#SBATCH --output=/code/slurm_logs/create-data-%j.out
#SBATCH --error=/code/slurm_logs/create-data-%j.err


conda activate nemo

mkdir -p [YOUR_FILEPATH]/slurm_stdout/$SLURM_JOB_ID

echo 'Create '

python3 [YOUR_FILEPATH]/StoRM/preprocessing/create_data_noisetype_name.py --task enh --speech pvqd --noise chime