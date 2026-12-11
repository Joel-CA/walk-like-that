#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${WLT_PYTHON:-.envs/walk-like-that/bin/python}"
checkpoint="${WLT_CHECKPOINT:-checkpoints/epoch_0100.pt}"
if [[ ! -f "$checkpoint" ]] && [[ -f "runs/joint_final_20261109/checkpoints/epoch_0100.pt" ]]; then
  checkpoint="runs/joint_final_20261109/checkpoints/epoch_0100.pt"
fi
if [[ ! -f "$checkpoint" ]]; then
  echo "Missing $checkpoint. Run 'python scripts/download_checkpoint.py' first (or pass --checkpoint PATH)." >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "$python_bin" -m walk_like_that.inference.interactive \
  --checkpoint "$checkpoint" --data data/100style.pkl --device auto "$@"
