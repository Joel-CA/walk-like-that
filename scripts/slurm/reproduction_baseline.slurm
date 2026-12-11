#!/usr/bin/env bash
#SBATCH --job-name=wlt-repro100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=baseline_%j.log
set -euo pipefail
: "${1:?dataset path}" "${2:?output directory}" "${3:?stage: fresh or resume}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-reproduction-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" - "$1" "$2" "$3" <<'PY'
import json,pickle,sys,torch,importlib.metadata
from pathlib import Path
from walk_like_that.config import Config
from walk_like_that.evaluation.benchmark import digest
from walk_like_that.data.reproduction_protocol import apply_manifest,json_hash
for p,sha in json.loads(Path('snapshot_manifest.json').read_text())['files'].items():
    assert digest(p)==sha,p
m=json.loads(Path('experiments/reproduction/diffusion_all100_carc.json').read_text())
c=Config.load('experiments/reproduction/candidate_v1.yaml')
with open(sys.argv[1],'rb') as f:data=pickle.load(f)
apply_manifest(data,c,m,sys.argv[1])
assert m['sampling']['total_updates']==937700
assert torch.cuda.is_available()
checkpoint=Path(sys.argv[2])/'latest.pt'
if sys.argv[3]=='fresh':assert not checkpoint.exists()
elif sys.argv[3]=='resume':
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['epoch']==49 and saved['step']==468850 and not saved['diagnostic_only']
    assert saved['data_protocol_sha256']==json_hash(m)
else:raise ValueError('Unknown baseline stage')
runtime=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0),stage=sys.argv[3],
             packages={name:importlib.metadata.version(name) for name in ('numpy','scipy','PyYAML','wandb','pytest')},
             snapshot_manifest_sha256=digest('snapshot_manifest.json'),data_protocol_sha256=json_hash(m))
Path('runtime_'+sys.argv[3]+'.json').write_text(json.dumps(runtime,indent=2)+'\n')
print('Verified source, data, protocol, epoch boundary and CUDA',flush=True)
PY
"$python_bin" -m pytest -q
resume_args=()
if [[ "$3" == resume ]]; then resume_args=(--resume "$2/latest.pt"); fi
"$python_bin" -m walk_like_that.train_diffusion \
  --data "$1" --output "$2" --config experiments/reproduction/candidate_v1.yaml \
  --data-manifest experiments/reproduction/diffusion_all100_carc.json \
  --device cuda --epochs-per-invocation 50 "${resume_args[@]}" \
  --preview-every 1 --preview-styles Neutral Zombie Aeroplane Dinosaur --preview-seconds 3 \
  --wandb --wandb-project walk-like-that \
  --wandb-name reproduction-all100-v1-seed42 --wandb-log-every 50
"$python_bin" - "$2" "$3" <<'PY'
import sys,torch
from pathlib import Path
saved=torch.load(Path(sys.argv[1])/'latest.pt',map_location='cpu',weights_only=False)
expected=50 if sys.argv[2]=='fresh' else 100
assert saved['epoch']+1==expected and saved['step']==expected*9377
assert not saved['diagnostic_only']
print(f'Completed {expected} epochs and {saved["step"]} updates',flush=True)
PY
