#!/usr/bin/env bash
#SBATCH --job-name=wlt-amass-ep11-20
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
# Submit with an absolute NFS --output path; launch.json and source are frozen.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from frozen NFS snapshot}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
"$python_bin" - <<'PY'
import hashlib, json, os
from pathlib import Path
import torch
from walk_like_that.data.amass_protocol import validate_protocol
from walk_like_that.data.preprocess_amass import file_hash, identity
p = json.loads(Path('launch.json').read_text())
for name, expected in json.loads(Path('source_hashes.json').read_text()).items():
    if file_hash(Path(name)) != expected:
        raise ValueError(f'Source snapshot changed: {name}')
for field in ('checkpoint', 'style_data'):
    if file_hash(Path(p[field])) != p[field+'_sha256']:
        raise ValueError(f'Launch input changed: {field}')
partition = json.loads(Path('amass_protocol.json').read_text())
cache = Path(p['amass_data'])
manifest = json.loads((cache/'manifest.json').read_text())
validate_protocol(partition, manifest, file_hash(cache/'manifest.json'))
if identity(partition) != p['partition_sha256']:
    raise ValueError('Partition changed')
for entry in manifest['entries']:
    path = (cache/entry['path']).resolve()
    if not path.is_relative_to(cache.resolve()) or file_hash(path) != entry['sha256']:
        raise ValueError(f'AMASS input changed: {entry["path"]}')
saved = torch.load(p['checkpoint'], map_location='cpu', weights_only=False)
if saved['epoch'] != 9 or saved['step'] != 187540 or saved['diagnostic_only']:
    raise ValueError('Expected the audited complete epoch-10 checkpoint')
if saved['joint_protocol']['partition_sha256'] != p['partition_sha256']:
    raise ValueError('Checkpoint partition differs')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable')
out = Path(p['output'])
# Exclusive receipt prevents concurrent/repeated use of this bounded launch.
with (out/'allocation_preflight.json').open('x') as f:
    json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], checkpoint_sha256=p['checkpoint_sha256'],
                   partition_sha256=p['partition_sha256'], cache_files=len(manifest['entries']),
                   gpu=torch.cuda.get_device_name(0), start_epoch=11, stop_epoch=20), f, indent=2)
print('Preflight passed: frozen inputs, CUDA and NFS writes; resuming epochs 11–20.', flush=True)
PY
# Values are serialized as NUL-delimited fields; never evaluated as shell code.
mapfile -d '' -t launch_args < <("$python_bin" - <<'PY'
import json,sys
p=json.load(open('launch.json'))
for v in (p['style_data'],p['amass_data'],p['output']):
    sys.stdout.write(v+'\0')
PY
)
bash scripts/slurm/train_cross_amass.slurm "${launch_args[0]}" "${launch_args[1]}" "${launch_args[2]}" \
    experiments/reproduction/diffusion_all100_carc.json resume amass_protocol.json
