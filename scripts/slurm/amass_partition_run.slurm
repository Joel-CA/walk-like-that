#!/usr/bin/env bash
#SBATCH --job-name=wlt-amass-holdout
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
set -euo pipefail
: "${1:?style data}" "${2:?cache directory}" "${3:?new run root}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python_bin=${WLT_PYTHON:-$HOME/.conda/envs/walk-like-that/bin/python}
# Verify the immutable launch snapshot before executing scientific code.
"$python_bin" - <<'PY'
import hashlib,json
from pathlib import Path
for name,sha in json.loads(Path('source_hashes.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
PY
bash scripts/slurm/train_cross_amass.slurm "$1" "$2" "$3/pilot" experiments/reproduction/diffusion_all100_carc.json pilot amass_protocol.json
"$python_bin" - "$3/pilot" <<'PY'
import json,math,sys,torch
from pathlib import Path
from walk_like_that.data.preprocess_amass import identity
p=Path(sys.argv[1]);saved=torch.load(p/'latest.pt',map_location='cpu',weights_only=False)
protocol=json.loads(Path('amass_protocol.json').read_text())
assert saved['step']==128 and saved['diagnostic_only']
assert saved['joint_protocol']['partition_sha256']==identity(protocol)
r=json.loads((p/'amass_development/epoch_0001.json').read_text())
assert r['protocol_sha256']==identity(protocol)
assert set(r['per_subset_mse'])==set(protocol['development_probes'])
assert math.isfinite(r['macro_mse']) and all(math.isfinite(v) for v in r['per_subset_mse'].values())
assert {x['path'] for x in r['clips']}<=set(protocol['splits']['development'])
metrics=json.loads((p/'source_metrics_epoch_0001.json').read_text())
assert all(metrics[k]['samples']>0 and math.isfinite(metrics[k]['mse']) for k in ('100style','amass'))
(p/'PILOT_GATE_PASSED.json').write_text(json.dumps(dict(partition_sha256=identity(protocol),step=saved['step'],amass_development_mse=r['macro_mse']),indent=2)+'\n')
print('Pilot gates passed; starting independently initialized training.')
PY
# Fresh weights; no resume/fork from the diagnostic pilot or existing exploratory run.
bash scripts/slurm/train_cross_amass.slurm "$1" "$2" "$3/train" experiments/reproduction/diffusion_all100_carc.json fresh amass_protocol.json
