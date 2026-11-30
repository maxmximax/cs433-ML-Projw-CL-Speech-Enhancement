# Training on GNoto

How to set up and run the CR (predictive) model on GNoto (gnoto.epfl.ch, EPFL JupyterHub with a GPU).
GNoto has no SLURM, so we call the Python scripts directly from a JupyterLab terminal.
On GNoto your home folder is `/home`.

Tip: paste commands one line at a time. The JupyterLab terminal can break long pasted lines.

## 1. One-time setup

```bash
cd /home
git clone https://github.com/maxmximax/cs433-ML-Projw-CL-Speech-Enhancement.git
python -m venv --system-site-packages /home/venvs/se
source /home/venvs/se/bin/activate
pip install -r /home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified/requirements-gnoto.txt
```

`--system-site-packages` reuses the GPU build of torch that GNoto already has. Use `requirements-gnoto.txt`, not `requirements.txt`: the old pins (torch 2.5.1, numpy 1.26) don't install on GNoto's Python 3.13.

Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

## 2. Data and pretrained model (not in git)

Both are on Alina's Google Drive. Open them with your **EPFL** Google account, not Gmail.

| What | Where on Drive | Put it on GNoto at |
|---|---|---|
| Dataset `pvqd_enh_chime` (1,763 clean/noisy pairs, 226 MB) | dataset folder shared by Alina | `/home/data/pvqd_enh_chime/` |
| Pretrained checkpoint `predictive.nemo` (84 MB, trained on WSJ0 + CHiME) | project doc, "code" link, `NeMoSimplified/` | `/home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified/predictive.nemo` |

Upload with the ↑ button in the JupyterLab file browser (zip the dataset first, then `unzip` it on GNoto).

Then build the train/val/test manifests. The split is by speaker (236/30/30, seed 0), so no speaker appears in two splits. Each line also stores `snr`, `noise_type` and `speaker` for the curriculum:

```bash
cd /home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified
python preprocessing/make_manifests.py /home/data/pvqd_enh_chime
```

## 3. Train

Always run from `NeMoSimplified/` with the venv active:

```bash
source /home/venvs/se/bin/activate
cd /home/cs433-ML-Projw-CL-Speech-Enhancement/NeMoSimplified
```

Quick test (1 epoch, about 5 minutes):

```bash
export BATCH=1 EPOCHS=1 EXP_DIR=/home/experiments/smoke CKPT=$PWD/predictive.nemo
bash train_gnoto.sh /home/data/pvqd_enh_chime finetune
```

Full run in the background (it keeps going if you close the tab):

```bash
export BATCH=1 EPOCHS=200 EXP_DIR=/home/experiments/baseline CKPT=$PWD/predictive.nemo
nohup bash train_gnoto.sh /home/data/pvqd_enh_chime finetune > /home/baseline.log 2>&1 &
```

- `finetune` starts from `predictive.nemo`; `scratch` starts from random weights.
- Settings: `BATCH` (default 4), `EPOCHS` (default 200), `EXP_DIR` (default `~/experiments`), `CKPT`, `WORKERS` (default 2), `WANDB` (`true` to log to W&B).
- **Use `BATCH=1`.** The GNoto GPU has 9.3 GB and batch 4 runs out of memory.
- **Use a new `EXP_DIR` for every experiment.** A run resumes automatically from any checkpoint already in its folder.
- Early stopping ends a run after 20 epochs without a better val SI-SDR. One epoch takes about 5 minutes.
- If GNoto stops your server, rerun the same command and it resumes from the last checkpoint.

Curriculum runs (easy-first / hard-first): see `curriculum/README.md`.

## 4. Check results

Validation SI-SDR, PESQ and ESTOI per epoch, for every run:

```bash
python show_results.py                               # all runs under /home/experiments
python show_results.py /home/experiments/baseline   # one run
```

Follow a running job: `grep val_sisdr /home/baseline.log | tail -5`

Checkpoints are in `<EXP_DIR>/pred_finetune/checkpoints/`. The file name shows the val SI-SDR of each saved epoch.

## 5. Reference: the noisy input

We report each metric as the improvement over the noisy input, as in Alina's paper. `score_noisy.py` scores the noisy files against the clean ones with no model, using the same metric settings as validation:

```bash
python score_noisy.py /home/data/pvqd_enh_chime/dataset_val.json
```

It prints the mean overall and by noise type, input SNR and speaker group, and writes one row per file to `noisy_scores_val.csv` next to the manifest.

Val set (178 files), noisy input: SI-SDR 3.63 dB, PESQ 1.16, ESTOI 0.51.

## Changes to Alina's code

| File | Change |
|---|---|
| `examples/audio/conf/predictive.yaml` | Fixed the corrupted ESTOI line `fs: ${model.sample_rate}nts/predictive.nemo`. |
| `nemo/.../preprocessing/segment.py`, `feature_loader.py` | `np.sctypes` (removed in NumPy 2) replaced with `np.issubdtype`. |
| `nemo/collections/audio/models/enhancement.py` | `training_step` ran the model twice and threw the first result away. Removed the unused pass to save GPU memory and time. |
| `nemo/.../preprocessing/collections.py` | Silenced the `DEBUG item manifest_key` prints that flooded the log. |
| `requirements.txt` | Added packages the audio models import but the list was missing. |
