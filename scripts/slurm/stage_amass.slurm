#!/usr/bin/env bash
#SBATCH --job-name=stage-amass
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=$CLUSTER_SCRATCH/amass/stage_%j.log
set -euo pipefail

AMASS_DIR="$CLUSTER_SCRATCH/amass"
DOWNLOAD_DIR="${AMASS_DIR}/downloads"
EXTRACT_DIR="${AMASS_DIR}/extracted"
CANONICAL_DIR="${1:?new v2 output directory required}"
BODY_MODEL_DIR="${2:?licensed SMPL-H directory required}"
TARGET_CHECKPOINT="${3:?target skeleton checkpoint required}"
[[ ! -e "$CANONICAL_DIR" ]] || { echo 'Refusing to reuse a cache directory'; exit 1; }

mkdir -p "${DOWNLOAD_DIR}" "${EXTRACT_DIR}"
cd "${SLURM_SUBMIT_DIR:?submit from the versioned source snapshot}"

export PATH="$HOME/.conda/envs/walk-like-that/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONUNBUFFERED=1
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}

echo "=== AMASS Extraction & Preprocessing Pipeline ==="
echo "Date: $(date -u)"
echo "Node: $(hostname)"
echo "Cores: ${SLURM_CPUS_PER_TASK:-8}"

# Extract any downloaded tar.bz2 files into extracted/
for tarfile in "${DOWNLOAD_DIR}"/*.tar.bz2; do
    [ -f "$tarfile" ] || continue
    name=$(basename "$tarfile" .tar.bz2)
    marker="${EXTRACT_DIR}/.${name}_extracted"
    if [ ! -f "$marker" ]; then
        echo "Extracting $tarfile into ${EXTRACT_DIR}..."
        tar -xjf "$tarfile" -C "${EXTRACT_DIR}"
        touch "$marker"
        echo "Extraction of $name complete."
    else
        echo "Already extracted: $name"
    fi
done

# Run batch preprocessing into canonical 23-joint heading-frame format
echo "Running batch preprocessing into ${CANONICAL_DIR}..."
"$python_bin" -m walk_like_that.data.preprocess_amass \
    --input-dir "${EXTRACT_DIR}" \
    --output-dir "${CANONICAL_DIR}" \
    --target-fps 30 \
    --workers 1 \
    --body-model-dir "$BODY_MODEL_DIR" \
    --target-checkpoint "$TARGET_CHECKPOINT"

echo "Preprocessed files in ${CANONICAL_DIR}: $(find "${CANONICAL_DIR}" -name '*.npz' | wc -l)"
echo "=== Staging Complete: $(date -u) ==="
