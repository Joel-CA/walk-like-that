#!/usr/bin/env bash
#SBATCH --job-name=wlt-lr-refine
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%2
#SBATCH --output=refine_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?checkpoint directory}" "${3:?results directory}" "${4:?completed evaluation directory}"
variants=(lr_1e4 lr_3e5)
rates=(0.0001 0.00003)
variant=${variants[${SLURM_ARRAY_TASK_ID:?}]}
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-refine-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
mkdir -p "$3/$variant"
"$python_bin" -m walk_like_that.evaluation.select_checkpoint \
  --reports "$4" --checkpoints "$2" --output "$3/$variant/selection.json" \
  --config "$3/$variant/config.yaml" --learning-rate "${rates[$SLURM_ARRAY_TASK_ID]}"
source_checkpoint=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$3/$variant/selection.json")
"$python_bin" -m pytest -q tests/test_attention_inference.py tests/test_benchmark.py
"$python_bin" -m walk_like_that.main train \
  --data "$1" --fork-from "$source_checkpoint" --output "$3/$variant" \
  --config "$3/$variant/config.yaml" --device cuda \
  --preview-every 1 --preview-seconds 3 \
  --preview-styles Neutral Zombie Aeroplane Dinosaur --keep-epoch-checkpoints \
  --eval-manifest experiments/lr_refinement/manifest_carc.json \
  --wandb --wandb-project walk-like-that \
  --wandb-name "lr-refinement-${variant}-${SLURM_ARRAY_JOB_ID}" --wandb-log-checkpoints
