#!/usr/bin/env bash
# Reproduction serial allocation Slurm runner script.
# Slurm executes this script with: <script> <key>
# Working directory ($PWD) is set to the canonical evaluation root by --chdir.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/wlt-${1:-unknown}-${SLURM_JOB_ID:-manual}"

python_bin=${WLT_PYTHON:-${WLT_PYTHON:-python}}
if [[ ! -x "$python_bin" ]]; then
    python_bin=$(command -v python3)
fi

# Locate reproduction_entrypoint.py across PWD, SLURM_SUBMIT_DIR, and script directory
entrypoint=""
for candidate in "$PWD/reproduction_entrypoint.py" \
                 "${SLURM_SUBMIT_DIR:-}/reproduction_entrypoint.py" \
                 "$(dirname "$0")/reproduction_entrypoint.py"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
        entrypoint="$candidate"
        break
    fi
done

if [[ -z "$entrypoint" ]]; then
    echo "ERROR: Could not find reproduction_entrypoint.py (PWD=$PWD, SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset})" >&2
    exit 2
fi

cd "$(dirname "$entrypoint")"
exec "$python_bin" -u "$entrypoint" "$@"
