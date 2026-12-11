#!/usr/bin/env bash
#SBATCH --job-name=wlt-loss-ablate
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%2
#SBATCH --output=loss_%A_%a.log
set -euo pipefail
: "${1:?data path}" "${2:?epoch-26 checkpoint}" "${3:?results directory}"
variants=(control velocity_003 contact_001)
variant=${variants[${SLURM_ARRAY_TASK_ID:?}]}
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-loss-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" - "$2" "experiments/loss_ablation/$variant.yaml" "$variant" <<'PY'
import sys,torch,yaml
from walk_like_that.evaluation.benchmark import digest
path,config_path,variant=sys.argv[1:]
assert digest(path)=='4608516ddf9b69cf1b683e6006936b11a26415cfc1d5e04f8337359c32004f34'
saved=torch.load(path,map_location='cpu',weights_only=False)
assert saved['epoch']+1==26 and saved['step']==319280
expected={**saved['config'],'epochs':29,'learning_rate':3e-5}
if variant=='velocity_003':expected['velocity_weight']=.03
if variant=='contact_001':expected.update(foot_contact_mode='velocity',foot_weight=.01)
assert yaml.safe_load(open(config_path))==expected
print('Verified paired source checkpoint and exact ablation configuration',flush=True)
PY
"$python_bin" -m pytest -q tests/test_attention_inference.py tests/test_benchmark.py \
  tests/test_experiment.py::test_epoch_preview_preserves_rng_and_logs_video \
  tests/test_experiment.py::test_velocity_contact_detects_stationary_raised_ankles
"$python_bin" -m walk_like_that.main train \
  --data "$1" --fork-from "$2" --output "$3/$variant" \
  --config "experiments/loss_ablation/$variant.yaml" --device cuda \
  --preview-every 1 --preview-seconds 3 \
  --preview-styles Neutral Zombie Aeroplane Dinosaur --keep-epoch-checkpoints \
  --eval-manifest experiments/lr_refinement/manifest_carc.json --eval-video \
  --wandb --wandb-project walk-like-that \
  --wandb-name "loss-ablation-${variant}-${SLURM_ARRAY_JOB_ID}" --wandb-log-checkpoints
