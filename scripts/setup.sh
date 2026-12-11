#!/usr/bin/env bash
set -euo pipefail
git submodule update --init --recursive
conda env create -f environment.yaml
