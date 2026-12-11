#!/usr/bin/env bash
#SBATCH --job-name=wlt-style-debug
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2%2
#SBATCH --output=slurm_%A_%a.log
set -euo pipefail

# Submit from an isolated code snapshot. Supply account via sbatch --account.
# Arguments: absolute data.pkl, source checkpoint, experiment output directory.
: "${1:?data path required}" "${2:?checkpoint path required}" "${3:?output directory required}"
variants=(continuation history_mask_50 velocity_contact)
variant=${variants[${SLURM_ARRAY_TASK_ID:?}]}
code_root=${SLURM_SUBMIT_DIR:?}
cd "$code_root"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-mpl-${SLURM_JOB_ID}
export PYTHONPATH="$code_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
output="$3/$variant"
mkdir -p "$output"
"$python_bin" -c 'import torch, walk_like_that; print("Source:", walk_like_that.__file__); print("GPU:", torch.cuda.get_device_name()); print("PyTorch:", torch.__version__)'
# This regression exercises the actual GPU's no-grad inference implementation.
"$python_bin" -m pytest -q tests/test_attention_inference.py
"$python_bin" -m walk_like_that.main train \
  --data "$1" --fork-from "$2" --output "$output" \
  --config "experiments/style_debug/$variant.yaml" --device cuda \
  --preview-every 1 --preview-seconds 3 \
  --preview-styles Neutral Zombie Aeroplane Dinosaur --keep-epoch-checkpoints \
  --wandb --wandb-project walk-like-that \
  --wandb-name "style-debug-${variant}-${SLURM_ARRAY_JOB_ID}" \
  --wandb-log-checkpoints
