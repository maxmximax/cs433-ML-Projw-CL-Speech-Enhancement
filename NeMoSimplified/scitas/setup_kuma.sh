#!/bin/bash
# One-time setup on the SCITAS Kuma login node (kuma.hpc.epfl.ch).
#
# Usage, from NeMoSimplified/:
#   bash scitas/setup_kuma.sh [data_dir]
#
# Creates the venv ~/venvs/se (torch with CUDA from pip + requirements-gnoto.txt)
# and, if data_dir is given, writes the manifests there (same seed-0 speaker split
# as on GNoto: 236 / 30 / 30 speakers).
set -euo pipefail
cd "$(dirname "$0")/.."   # NeMoSimplified/

module load gcc python
python --version

VENV=${VENV:-$HOME/venvs/se}
if [ ! -d "$VENV" ]; then
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip
# Kuma GPU nodes have driver CUDA 12.6: the default pip torch (CUDA 13) cannot use them.
pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-gnoto.txt

python -c "import torch, lightning; print('torch', torch.__version__, 'lightning', lightning.__version__)"

if [ $# -ge 1 ]; then
    DATA=$(realpath "$1")
    python preprocessing/make_manifests.py "$DATA"
    ls -l "$DATA"/dataset_*.json
fi

echo "Done. The login node has no GPU: check CUDA inside a job (scitas/train_kuma.sbatch prints it)."
