"""Live Slurm allocation entry point for reproduction full-evaluation jobs.

Connects the pinned execution plan, allocation key, StorageBudget aggregate watchdog,
and bounded Adapters (verify/audit) to reproduction_runtime.execute. Sanitizes
ambient SBATCH_* overrides, validates actual scheduler resources, and manages exclusive
attempt directories under the canonical evaluation root.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduction_adapters import Adapters
from reproduction_runtime import execute
from reproduction_serial import allocations, require, OUTPUT_LIMIT
from reproduction_storage import StorageBudget


def sanitize_sbatch_environment():
    """Remove ambient SBATCH_* environment overrides to prevent child contamination."""
    removed = {}
    for key in list(os.environ.keys()):
        if key.startswith('SBATCH_'):
            removed[key] = os.environ.pop(key)
    return removed


def query_raw_allocation(job_id, timeout=15):
    """Query live Slurm allocation for the job ID via scontrol."""
    require(bool(job_id) and re.fullmatch(r'[1-9][0-9]*', str(job_id)), f'Invalid job ID: {job_id}')
    proc = subprocess.run(
        ['scontrol', 'show', 'job', '-o', str(job_id)],
        capture_output=True, text=True, timeout=timeout
    )
    require(proc.returncode == 0, f'scontrol failed (exit {proc.returncode}): {proc.stderr.strip()}')
    return proc.stdout.strip()


def run_entrypoint(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', help='Allocation key (e.g. generation_00..09, scoring)')
    parser.add_argument('--root', type=Path, default=None,
                        help='Canonical evaluation root directory containing all outputs, attempts, logs (default: cwd)')
    parser.add_argument('--plan', type=Path, default=None,
                        help='Path to pinned plan.json (default: <root>/plan.json)')
    parser.add_argument('--attempt', type=Path, default=None,
                        help='Path to exclusive attempt directory (default: <root>/attempts/<key>_<job_id>)')
    parser.add_argument('--job-id', default=None,
                        help='Slurm job ID (default: $SLURM_JOB_ID)')
    parser.add_argument('--raw-allocation', default=None,
                        help='Raw allocation string or path to file containing it (default: queried via scontrol)')
    parser.add_argument('--limit', type=int, default=OUTPUT_LIMIT,
                        help='Output storage budget ceiling in bytes (default: 100 GiB)')
    parser.add_argument('--reserve', type=int, default=1024**3,
                        help='Filesystem free-space reserve in bytes (default: 1 GiB)')

    args = parser.parse_args(argv)

    sanitize_sbatch_environment()

    # 1. Allocation key validation
    valid_keys = {spec['key']: spec for spec in allocations()}
    require(args.key in valid_keys, f'Unknown allocation key: {args.key}; valid keys: {sorted(valid_keys)}')

    # 2. Evaluation root validation
    root = (args.root if args.root is not None else Path.cwd()).resolve()
    require(root == root.resolve() and root.is_dir(), f'Evaluation root must be an existing canonical directory: {root}')

    # 3. Pinned plan validation
    plan_path = (args.plan if args.plan is not None else root / 'plan.json').resolve()
    require(plan_path.is_file(), f'Pinned plan file not found: {plan_path}')
    try:
        plan = json.loads(plan_path.read_text())
    except Exception as exc:
        raise ValueError(f'Malformed plan JSON at {plan_path}: {exc}') from exc

    # Scoring shard resolution from verified generation attempts if not pre-pinned
    if args.key == 'scoring' and 'scoring' in plan and not plan['scoring'].get('shards'):
        attempts_dir = root / 'attempts'
        require(attempts_dir.is_dir(), f'Attempts directory not found for scoring: {attempts_dir}')
        resolved_shards = []
        for spec in allocations():
            if spec['kind'] != 'generation':
                continue
            k = spec['key']
            matches = sorted(p for p in attempts_dir.iterdir() if p.name == k or p.name.startswith(f'{k}_'))
            require(len(matches) == 1,
                    f'Expected exactly one completed attempt directory for {k}, found {matches}')
            shard_attempt_dir = matches[0]
            verified_file = shard_attempt_dir / 'verified.json'
            require(verified_file.is_file(), f'Shard verified.json not found: {verified_file}')
            v = json.loads(verified_file.read_text())
            require(v.get('complete') is True, f'Shard {k} not complete: {v}')
            inv_path = Path(v['inventory']).resolve()
            require(inv_path.is_file(), f'Shard inventory file not found: {inv_path}')
            resolved_shards.append({
                'key': k,
                'root': str((shard_attempt_dir / 'outputs').resolve()),
                'inventory': str(inv_path),
                'inventory_sha256': v['inventory_sha256'],
            })
        require(len(resolved_shards) == 10, f'Expected 10 generation shards, got {len(resolved_shards)}')
        plan.setdefault('scoring', {})['shards'] = resolved_shards

    # 4. Job ID resolution and validation
    job_id = args.job_id if args.job_id is not None else os.environ.get('SLURM_JOB_ID')
    require(bool(job_id) and re.fullmatch(r'[1-9][0-9]*', str(job_id)),
            f'A valid numeric job ID is required (set SLURM_JOB_ID or pass --job-id); got: {job_id}')
    job_id = str(job_id)

    # 5. Raw allocation string resolution
    if args.raw_allocation is not None:
        raw_alloc_path = Path(args.raw_allocation)
        if raw_alloc_path.is_file():
            raw_allocation = raw_alloc_path.read_text().strip()
        else:
            raw_allocation = args.raw_allocation.strip()
    else:
        raw_allocation = query_raw_allocation(job_id)
    require(bool(raw_allocation), 'Raw allocation string must not be empty')

    # 6. Exclusive attempt path resolution
    if args.attempt is not None:
        attempt = Path(args.attempt).resolve()
    else:
        attempts_dir = root / 'attempts'
        attempts_dir.mkdir(parents=True, exist_ok=True)
        attempt = (attempts_dir / f'{args.key}_{job_id}').resolve()

    require(attempt == attempt.resolve(), f'Attempt path must be canonical: {attempt}')
    require(not attempt.exists(), f'Attempt directory already exists; cannot retry: {attempt}')
    attempt.parent.mkdir(parents=True, exist_ok=True)

    # 7. Storage budget setup
    storage = StorageBudget(root, limit=args.limit, reserve=args.reserve)

    # 8. Bounded verification and audit adapters setup
    adapters = Adapters(attempt / 'records')

    # 9. Execute allocation
    result = execute(
        plan, args.key, attempt, raw_allocation, job_id,
        verify=adapters.verify,
        audit=adapters.audit,
        storage=storage
    )

    print(json.dumps(dict(key=args.key, job_id=job_id, status=result.get('status'),
                          complete=result.get('complete', False),
                          error=result.get('error'),
                          verification_sha256=result.get('verification_sha256')),
                     indent=2))

    return 0 if result.get('status') == 'completed' and result.get('complete') is True else 1


if __name__ == '__main__':
    sys.exit(run_entrypoint())
