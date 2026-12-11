#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
# chumpy's setup imports pip; cython_bbox needs the installed NumPy/Cython.
# PIP_NO_BUILD_ISOLATION uses inverted boolean semantics: 0 disables isolation.
export PIP_NO_BUILD_ISOLATION=0
conda env create -f scripts/video_reference/environment.yaml "$@"
