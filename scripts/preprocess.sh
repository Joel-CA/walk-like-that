#!/usr/bin/env bash
set -euo pipefail
python -m walk_like_that.data.preprocess_100style --input-dir "${1:?BVH directory required}" --output-path "${2:-data/100style.pkl}" "${@:3}"
