#!/usr/bin/env bash
#SBATCH --job-name=wlt-eval-p3
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=runs/eval_partition_v3_%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?submit from the versioned source snapshot}"

STYLE_DATA="${1:-$REMOTE_REPO/data/100style.pkl}"
CHECKPOINT="${2:-$REMOTE_REPO/runs/checkpoints/latest.pt}"
OUTPUT_DIR="${3:-runs/eval_partition_v3_${SLURM_JOB_ID:-local}}"
# This legacy style benchmark is incompatible with all100 checkpoints. Never
# silently select its historical holdout labels for a partition-v3 model.
# Joint-training development reports are produced by train_diffusion instead.
MANIFEST="${4:?explicit checkpoint-compatible benchmark manifest required}"

mkdir -p "${OUTPUT_DIR}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-eval-${SLURM_JOB_ID:-local}

python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}

echo "=== Walk Like That: Partition-V3 Checkpoint Evaluation ==="
echo "Date: $(date -u)"
echo "Node: $(hostname)"
echo "Style data: ${STYLE_DATA}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Manifest: ${MANIFEST}"
echo "Output directory: ${OUTPUT_DIR}"
echo "CUDA available: $("$python_bin" -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')")"

# Preflight validation tests
"$python_bin" -m pytest -q --tb=short tests/test_attention_inference.py tests/test_benchmark.py

# Execute benchmark evaluation with unbuffered output and log tee
set -o pipefail
mkdir -p "${OUTPUT_DIR}"
"$python_bin" -u -m walk_like_that.evaluation.benchmark \
  --data "${STYLE_DATA}" \
  --manifest "${MANIFEST}" \
  --checkpoint "${CHECKPOINT}" \
  --output "${OUTPUT_DIR}" \
  --device cuda \
  --video \
  --wandb \
  --wandb-project walk-like-that \
  --wandb-name "eval-partition-v3-${SLURM_JOB_ID:-local}" 2>&1 | tee "${OUTPUT_DIR}/benchmark.log"
