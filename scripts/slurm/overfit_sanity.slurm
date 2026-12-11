#!/usr/bin/env bash
#SBATCH --job-name=wlt-overfit-sanity
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-1%2
#SBATCH --output=overfit_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?copied checkpoint}" "${3:?results directory}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-overfit-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
task=${SLURM_ARRAY_TASK_ID:?}
variants=(full reconstruction)
if ((task < 0 || task > 1)); then echo 'Unexpected task' >&2; exit 2; fi
variant=${variants[$task]}
"$python_bin" - "$1" "$2" <<'PY'
import json,sys,pickle,torch
from pathlib import Path
from walk_like_that.config.default import Config
from walk_like_that.evaluation.benchmark import digest
from walk_like_that.evaluation.overfit_sanity import prepare
for rel,sha in json.loads(Path('snapshot_manifest.json').read_text())['files'].items():
    assert digest(rel)==sha,f'Source mismatch: {rel}'
spec=json.loads(Path('experiments/overfit_sanity/protocol.json').read_text())
audit=json.loads(Path('experiments/overfit_sanity/source_audit.json').read_text())
assert audit['dataset_sha256'] in spec['allowed_data_sha256']
assert [{k:r[k] for k in spec['segments'][0]} for r in audit['segments']]==spec['segments']
for row in audit['segments']:
    for key,value in row['metrics'].items():
        limit=spec['gates']['native_trajectory_max_abs' if key=='native_trajectory_max_abs' else 'source_rotation_max_abs' if 'rotation' in key else 'source_position_max_m']
        assert value<=limit,(key,value,limit)
assert digest(sys.argv[1])==spec['remote_data_sha256']
assert digest(sys.argv[2])==spec['checkpoint_sha256']
saved=torch.load(sys.argv[2],map_location='cpu',weights_only=False)
assert saved['epoch']+1==spec['checkpoint_epoch'] and saved['step']==spec['checkpoint_step']
with open(sys.argv[1],'rb') as f:data=pickle.load(f)
batch,windows,segments,sha=prepare(data,Config(**saved['config']),spec)
assert sha==spec['selected_data_sha256'] and len(windows)==58
assert torch.cuda.is_available(),'CUDA required on the allocated GPU node'
print('Verified source snapshot, source-motion audit, cluster dataset, checkpoint and 58 fixed windows',flush=True)
PY
"$python_bin" -m pytest -q tests/test_overfit_sanity.py tests/test_attention_inference.py tests/test_benchmark.py
"$python_bin" -m walk_like_that.evaluation.overfit_sanity \
  --data "$1" --checkpoint "$2" --protocol experiments/overfit_sanity/protocol.json \
  --output "$3/$variant" --variant "$variant" --device cuda \
  --wandb --wandb-project walk-like-that \
  --wandb-name "overfit-sanity-${variant}-${SLURM_ARRAY_JOB_ID}" --wandb-log-checkpoints
