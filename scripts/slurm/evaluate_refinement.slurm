#!/usr/bin/env bash
#SBATCH --job-name=wlt-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-3%2
#SBATCH --output=eval_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?checkpoint directory}" "${3:?results directory}"
variants=(epoch18 continuation history_mask_50 velocity_contact)
variant=${variants[${SLURM_ARRAY_TASK_ID:?}]}
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-eval-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" -m pytest -q tests/test_attention_inference.py tests/test_benchmark.py
"$python_bin" -m walk_like_that.evaluation.benchmark \
  --data "$1" --manifest experiments/lr_refinement/manifest_carc.json \
  --checkpoint "$2/$variant.pt" --output "$3/$variant" --device cuda --video \
  --wandb --wandb-project walk-like-that \
  --wandb-name "expanded-eval-${variant}-${SLURM_ARRAY_JOB_ID}"
