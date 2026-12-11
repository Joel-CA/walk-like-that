#!/usr/bin/env bash
#SBATCH --job-name=wlt-velocity-repeat
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%2
#SBATCH --output=replication_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?copied input checkpoint directory}" "${3:?results directory}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-repeat-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
task=${SLURM_ARRAY_TASK_ID:?}
variants=(control velocity_003)
variant=${variants[$((task % 2))]}
if ((task < 4)); then checkpoint_name=epoch_0026.pt; else checkpoint_name=${variant}_0029.pt; fi
"$python_bin" - "$2/$checkpoint_name" "$checkpoint_name" "$variant" <<'PY'
import json,sys,torch,yaml
from pathlib import Path
from walk_like_that.evaluation.benchmark import digest
path,name,variant=sys.argv[1:]
for rel,sha in json.loads(Path('snapshot_manifest.json').read_text())['files'].items():
    assert digest(rel)==sha, f'Source mismatch: {rel}'
spec=json.loads(Path('experiments/velocity_replication/inputs.json').read_text())[name]
assert digest(path)==spec['sha256']
saved=torch.load(path,map_location='cpu',weights_only=False)
assert saved['epoch']+1==spec['epoch'] and saved['step']==spec['step']
expected={**saved['config'],'epochs':29,'learning_rate':3e-5}
if variant=='velocity_003': expected['velocity_weight']=.03
assert yaml.safe_load(Path(f'experiments/loss_ablation/{variant}.yaml').read_text())==expected
print('Verified snapshot, checkpoint and paired configuration',flush=True)
PY
"$python_bin" -m pytest -q tests/test_attention_inference.py tests/test_benchmark.py \
  tests/test_experiment.py::test_fork_seed_pairs_noise_preserves_adam_and_resumes \
  tests/test_experiment.py::test_invalid_fork_seed_is_rejected_before_loading_data \
  tests/test_experiment.py::test_epoch_preview_preserves_rng_and_logs_video \
  tests/test_experiment.py::test_velocity_contact_detects_stationary_raised_ankles
if ((task < 4)); then
  seeds=(2027 2028)
  seed=${seeds[$((task / 2))]}
  "$python_bin" -m walk_like_that.main train \
    --data "$1" --fork-from "$2/$checkpoint_name" --fork-seed "$seed" \
    --output "$3/training/seed_${seed}/$variant" \
    --config "experiments/loss_ablation/$variant.yaml" --device cuda \
    --preview-every 1 --preview-seconds 3 \
    --preview-styles Neutral Zombie Aeroplane Dinosaur --keep-epoch-checkpoints \
    --eval-manifest experiments/lr_refinement/manifest_carc.json --eval-video \
    --wandb --wandb-project walk-like-that \
    --wandb-name "velocity-repeat-${variant}-seed${seed}-${SLURM_ARRAY_JOB_ID}" --wandb-log-checkpoints
elif ((task < 6)); then
  checksum=$("$python_bin" -c 'import json,sys; print(json.load(open("experiments/velocity_replication/inputs.json"))[sys.argv[1]]["sha256"])' "$checkpoint_name")
  "$python_bin" -m walk_like_that.evaluation.reference_diagnostics \
    --data "$1" --checkpoint "$2/$checkpoint_name" --expected-sha256 "$checksum" \
    --manifest experiments/velocity_replication/reference_manifest_carc.json \
    --output "$3/diagnostics/$variant" --device cuda \
    --wandb --wandb-project walk-like-that \
    --wandb-name "velocity-reference-${variant}-epoch29-${SLURM_ARRAY_JOB_ID}"
else
  echo 'Unexpected array task' >&2
  exit 2
fi
