#!/usr/bin/env bash
#SBATCH --job-name=wlt-mask-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from immutable pilot source}"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/wlt-mask-mpl-${SLURM_JOB_ID}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$HOME/.conda/envs/walk-like-that/bin/python" -u -m walk_like_that.train_mask_pilot \
  --plan plan.json --arm "${1:?arm index required}" --plan-sha256 "${2:?plan digest required}" --device cuda
