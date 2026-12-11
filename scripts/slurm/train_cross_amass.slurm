#!/usr/bin/env bash
#SBATCH --job-name=wlt-cross-amass
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=$CLUSTER_SCRATCH/runs/cross_amass_%j.log

set -euo pipefail

STYLE_DATA="${1:?100STYLE pickle required}"
AMASS_DATA="${2:?completed v2 AMASS cache required}"
OUTPUT_DIR="${3:?new output directory required}"
DATA_MANIFEST="${4:?frozen all100 protocol manifest required}"
STAGE="${5:-pilot}"
AMASS_PROTOCOL="${6:?frozen AMASS partition required}"
SAMPLING_MODE=balanced
extra=()
case "$STAGE" in
  pilot) [[ ! -e "$OUTPUT_DIR/latest.pt" ]]; extra=(--max-steps 128) ;;
  fresh) [[ ! -e "$OUTPUT_DIR/latest.pt" ]] ;;
  resume) [[ -f "$OUTPUT_DIR/latest.pt" ]]; extra=(--resume "$OUTPUT_DIR/latest.pt") ;;
  *) echo 'stage must be pilot, fresh or resume'; exit 1 ;;
esac

mkdir -p "${OUTPUT_DIR}"
cd "${SLURM_SUBMIT_DIR:?submit from the versioned source snapshot}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/wlt-cross-${SLURM_JOB_ID:-local}

python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}

echo "=== Walk Like That: Cross-Dataset (100STYLE + AMASS) Training ==="
echo "Date: $(date -u)"
echo "Node: $(hostname)"
echo "Style dataset: ${STYLE_DATA}"
echo "AMASS dataset: ${AMASS_DATA}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Sampling mode: ${SAMPLING_MODE}"
echo "CUDA available: $("$python_bin" -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')")"

# Execute joint diffusion training
"$python_bin" -m walk_like_that.train_diffusion \
    --data "${STYLE_DATA}" \
    --data-manifest "${DATA_MANIFEST}" \
    --amass-protocol "${AMASS_PROTOCOL}" \
    --amass-data-path "${AMASS_DATA}" \
    --dataset-sampling-mode "${SAMPLING_MODE}" \
    --amass-ratio 0.5 \
    --amass-stride 10 \
    --output "${OUTPUT_DIR}" \
    --config experiments/reproduction/candidate_v1.yaml \
    --device cuda \
    --epochs 100 \
    --epochs-per-invocation 10 "${extra[@]}" \
    --keep-epoch-checkpoints \
    --preview-every 1 \
    --preview-styles Neutral Zombie Aeroplane Dinosaur \
    --preview-seconds 3 \
    --wandb \
    --wandb-project walk-like-that \
      --wandb-name "cross-amass-v3-${STAGE}" \
    --wandb-log-every 50

echo "=== Training invocation completed: $(date -u) ==="
