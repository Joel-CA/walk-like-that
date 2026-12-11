#!/usr/bin/env bash
#SBATCH --job-name=wlt-eval-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4%2
#SBATCH --output=runs/history_mask_pilot_v1_20261110/logs/eval_%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?submit from immutable pilot source}"

export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/wlt-eval-mpl-${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"

python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}

DATA="${1:-$REMOTE_REPO/data/100style.pkl}"
BASE_DIR="${2:-$REMOTE_REPO/runs/history_mask_pilot_v1_20261110}"
OUTPUT_ROOT="${BASE_DIR}/evaluations"

checkpoints=(
  "$REMOTE_REPO/runs/partition_v3_resume_e11_20_20261101/train/epoch_0100.pt"
  "${BASE_DIR}/outputs/seed4021_mask015/pilot.pt"
  "${BASE_DIR}/outputs/seed4021_mask030/pilot.pt"
  "${BASE_DIR}/outputs/seed4022_mask015/pilot.pt"
  "${BASE_DIR}/outputs/seed4022_mask030/pilot.pt"
)

names=(
  "baseline_epoch0100"
  "seed4021_mask015"
  "seed4021_mask030"
  "seed4022_mask015"
  "seed4022_mask030"
)

INDEX="${SLURM_ARRAY_TASK_ID:-${3:-0}}"
CHECKPOINT="${checkpoints[$INDEX]}"
NAME="${names[$INDEX]}"
OUTPUT_DIR="${OUTPUT_ROOT}/${NAME}"

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${BASE_DIR}/logs"

echo "=== Walk Like That: History Masking Pilot Evaluation ==="
echo "Date: $(date -u)"
echo "Node: $(hostname)"
echo "Index: ${INDEX} (${NAME})"
echo "Checkpoint: ${CHECKPOINT}"
echo "Data: ${DATA}"
echo "Output: ${OUTPUT_DIR}"
echo "CUDA available: $("$python_bin" -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')")"

# Preflight checks
"$python_bin" -m pytest -q --tb=short tests/test_pose_attention_ablation.py tests/test_attention_inference.py

# Execute rollout evaluation using frozen three-pair blend & steering protocol
"$python_bin" -u -m walk_like_that.evaluation.pose_attention_ablation \
  --checkpoint "${CHECKPOINT}" \
  --data "${DATA}" \
  --output "${OUTPUT_DIR}" 2>&1 | tee "${OUTPUT_DIR}/evaluation.log"

echo "=== Evaluation completed successfully for ${NAME} ==="
