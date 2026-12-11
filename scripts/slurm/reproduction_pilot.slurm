#!/usr/bin/env bash
#SBATCH --job-name=wlt-budget-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@60
#SBATCH --output=pilot_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/wlt-pilot-${SLURM_JOB_ID}"
# exec lets the supervisor receive Slurm's batch-shell warning signal directly.
exec "${WLT_PYTHON:-python}" \
  ./reproduction_pilot.py --bundle "$PWD"
