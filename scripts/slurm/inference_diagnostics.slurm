#!/usr/bin/env bash
#SBATCH --job-name=wlt-infer-diag
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%2
#SBATCH --output=diagnostic_%A_%a.log
set -euo pipefail
: "${1:?absolute data path}" "${2:?copied checkpoint directory}" "${3:?results directory}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-infer-${SLURM_JOB_ID}
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" -m pytest -q tests/test_attention_inference.py tests/test_benchmark.py
epochs=(26 28)
checksums=(4608516ddf9b69cf1b683e6006936b11a26415cfc1d5e04f8337359c32004f34 403a866fa79ac5152d9b8482efdfc2a84ae4be2e9dcaa8038eb2bf66c82e7344)
run_diagnostic() {
  local mode=$1 index=$2 epoch=${epochs[$2]}
  local data_path=$3 checkpoint_dir=$4 result_dir=$5
  "$python_bin" -m "walk_like_that.evaluation.$mode" \
    --data "$data_path" --manifest experiments/lr_refinement/manifest_carc.json \
    --checkpoint "$checkpoint_dir/epoch_00${epoch}.pt" --expected-sha256 "${checksums[$index]}" \
    --output "$result_dir/$mode/epoch_00${epoch}" --device cuda \
    --wandb --wandb-project walk-like-that \
    --wandb-name "${mode}-epoch${epoch}-${SLURM_ARRAY_JOB_ID}"
}
case "${SLURM_ARRAY_TASK_ID:?}" in
  0|1) run_diagnostic inference_sweep "$SLURM_ARRAY_TASK_ID" "$1" "$2" "$3" ;;
  2)
    run_diagnostic reference_diagnostics 0 "$1" "$2" "$3"
    run_diagnostic reference_diagnostics 1 "$1" "$2" "$3"
    ;;
  *) echo 'Unexpected array task' >&2; exit 2 ;;
esac
