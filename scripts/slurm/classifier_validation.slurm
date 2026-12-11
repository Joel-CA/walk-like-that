#!/usr/bin/env bash
#SBATCH --job-name=wlt-classifier
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=classifier_%j.log
set -euo pipefail
: "${1:?dataset path}" "${2:?output checkpoint}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-classifier-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" - "$1" <<'PY'
import json,pickle,sys,torch
from pathlib import Path
from walk_like_that.evaluation.benchmark import digest
from walk_like_that.evaluation.classifier_validation import validate_manifest
for p,sha in json.loads(Path('snapshot_manifest.json').read_text())['files'].items():
    assert digest(p)==sha,p
m=json.loads(Path('experiments/reproduction/classifier_manifest_carc.json').read_text())
assert digest(sys.argv[1])==m['data_sha256']
with open(sys.argv[1],'rb') as f:data=pickle.load(f)
validate_manifest(data,m)
assert [len(m['splits'][s]) for s in ('train','validation','test')]==[610,100,100]
assert torch.cuda.is_available()
print('Verified snapshot, dataset, classifier partitions and CUDA',flush=True)
PY
"$python_bin" -m pytest -q tests/test_classifier_validation.py tests/test_adapted_loss.py tests/test_trajectory_records.py tests/test_reproduction_metrics.py tests/test_attention_inference.py
"$python_bin" -m walk_like_that.evaluation.style_accuracy \
  --data "$1" --output "$2" --manifest experiments/reproduction/classifier_manifest_carc.json \
  --epochs 20 --device cuda --cache-windows \
  --wandb --wandb-project walk-like-that \
  --wandb-name "classifier-validation-${SLURM_JOB_ID}" --wandb-log-checkpoints
