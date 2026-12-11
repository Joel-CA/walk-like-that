#!/usr/bin/env bash
#SBATCH --job-name=wlt-transfer
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-2%2
#SBATCH --output=transfer_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?copied checkpoint directory}" "${3:?results directory}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-transfer-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) variants=(control) ;;
  1) variants=(velocity_003) ;;
  2) variants=(overfit_full overfit_reconstruction) ;;
  *) echo 'Unexpected array task' >&2; exit 2 ;;
esac
"$python_bin" - "$1" "$2" <<'PY'
import json,sys,pickle,torch
from pathlib import Path
from walk_like_that.config.default import Config
from walk_like_that.evaluation.benchmark import digest,validate_manifest
from walk_like_that.evaluation.inference_transfer import validate_probes
for rel,sha in json.loads(Path('snapshot_manifest.json').read_text())['files'].items():
    assert digest(rel)==sha,f'Source mismatch: {rel}'
manifest=json.loads(Path('experiments/lr_refinement/manifest_carc.json').read_text())
spec=json.loads(Path('experiments/inference_transfer/probes.json').read_text())
assert digest(sys.argv[1])==manifest['data_sha256']
with open(sys.argv[1],'rb') as f:data=pickle.load(f)
for name,info in json.loads(Path('experiments/inference_transfer/inputs.json').read_text()).items():
    path=Path(sys.argv[2])/f'{name}.pt'
    assert digest(path)==info['sha256'],f'Checkpoint mismatch: {name}'
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['epoch']+1==info['epoch'] and saved['step']==info['step']
    assert saved.get('diagnostic_updates',0)==info['diagnostic_updates']
    assert bool(saved.get('diagnostic_only',False))== (not info['production'])
    config=Config(**saved['config'])
    validate_manifest(data,config,manifest);validate_probes(data,config,spec)
assert len(spec['cases'])==16 and len(spec['seeds'])==3
assert torch.cuda.is_available(),'CUDA required on the allocated GPU node'
print('Verified source snapshot, cluster dataset, all four checkpoints, fixed benchmark and 16 block cases',flush=True)
PY
"$python_bin" -m pytest -q tests/test_inference_transfer.py tests/test_attention_inference.py tests/test_benchmark.py tests/test_overfit_sanity.py
for variant in "${variants[@]}"; do
  checksum=$("$python_bin" -c 'import json,sys;print(json.load(open("experiments/inference_transfer/inputs.json"))[sys.argv[1]]["sha256"])' "$variant")
  "$python_bin" -m walk_like_that.evaluation.inference_transfer \
    --data "$1" --manifest experiments/lr_refinement/manifest_carc.json \
    --checkpoint "$2/$variant.pt" --expected-sha256 "$checksum" \
    --output "$3/$variant" --device cuda \
    --wandb --wandb-project walk-like-that \
    --wandb-name "transfer-${variant}-${SLURM_ARRAY_JOB_ID}"
done
