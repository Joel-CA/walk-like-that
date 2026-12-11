"""Serial reproduction evaluation coordinator for cluster.

Reconciles active/completed jobs via squeue and sacct, validates artifact completeness
and storage budget, and uses reproduction_serial.submit_one to submit the next allocation
in serial sequence.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduction_serial import (
    allocations,
    choose_next,
    digest,
    require,
    sbatch_command,
    submit_one,
    OUTPUT_LIMIT,
)


def query_squeue(user, timeout=15):
    """Query currently running or pending jobs for user."""
    proc = subprocess.run(
        ['squeue', '-u', user, '-h', '-o', '%i|%T|%j'],
        capture_output=True, text=True, timeout=timeout
    )
    require(proc.returncode == 0, f'squeue failed: {proc.stderr}')
    jobs = {}
    for line in proc.stdout.strip().splitlines():
        if not line.strip():
            continue
        parts = line.strip().split('|')
        if len(parts) == 3:
            job_id, state, name = parts
            jobs[job_id] = dict(state=state, name=name)
    return jobs


def query_sacct(user, start_date='2026-10-23', timeout=15):
    """Query accounting history for user jobs."""
    proc = subprocess.run(
        ['sacct', '-u', user, '-X', '-n', '-P', '--format=JobID,JobName,State,ExitCode', '-S', start_date],
        capture_output=True, text=True, timeout=timeout
    )
    require(proc.returncode == 0, f'sacct failed: {proc.stderr}')
    jobs = {}
    for line in proc.stdout.strip().splitlines():
        if not line.strip():
            continue
        parts = line.strip().split('|')
        if len(parts) >= 4:
            job_id, name, state, exit_code = parts[:4]
            if re.fullmatch(r'[1-9][0-9]*', job_id):
                jobs[job_id] = dict(name=name, state=state, exit_code=exit_code)
    return jobs


def measure_output_bytes(root):
    """Measure total bytes in output root directory."""
    total = 0
    for p in Path(root).rglob('*'):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def build_reconciliation(root, receipts, user, cpu_partition='main', *,
                         squeue_fn=query_squeue, sacct_fn=query_sacct):
    """Build observation dict for reproduction_serial.choose_next / submit_one."""
    now = time.time()
    squeue_jobs = squeue_fn(user)
    sacct_jobs = sacct_fn(user)

    observed_jobs = {}
    receipt_job_ids = {r['job_id']: k for k, r in receipts.items()}
    unexpected = []

    for jid, info in squeue_jobs.items():
        if info['name'].startswith('wlt-') and jid not in receipt_job_ids:
            unexpected.append(jid)

    attempts_dir = Path(root) / 'attempts'

    for spec in allocations():
        key = spec['key']
        receipt = receipts.get(key)
        if receipt is None:
            continue
        jid = receipt['job_id']
        is_queued = jid in squeue_jobs

        state = sacct_jobs.get(jid, {}).get('state', 'RUNNING' if is_queued else 'UNKNOWN')
        exit_code = sacct_jobs.get(jid, {}).get('exit_code', '0:0' if is_queued else 'UNKNOWN')

        artifacts_verified = False
        if not is_queued and state == 'COMPLETED' and exit_code == '0:0':
            attempt_dir = attempts_dir / f'{key}_{jid}'
            if not attempt_dir.is_dir():
                attempt_dir = attempts_dir / key
            if not attempt_dir.is_dir() and attempts_dir.is_dir():
                matching = sorted(p for p in attempts_dir.iterdir()
                                  if p.name == key or p.name.startswith(f'{key}_'))
                if len(matching) == 1:
                    attempt_dir = matching[0]
            if attempt_dir.is_dir():
                verified_path = attempt_dir / 'verified.json'
                if verified_path.is_file():
                    v = json.loads(verified_path.read_text())
                    if v.get('complete') is True:
                        if spec['kind'] == 'generation':
                            inv_path = Path(v.get('inventory', ''))
                            if inv_path.is_file() and digest(inv_path) == v.get('inventory_sha256'):
                                artifacts_verified = True
                        else:  # scoring
                            artifacts_verified = True

        observed_jobs[key] = dict(
            job_id=jid,
            queued=is_queued,
            state=state,
            exit_code=exit_code,
            artifacts_verified=artifacts_verified
        )

    output_bytes = measure_output_bytes(root)

    return dict(
        checked_at=now,
        queue_complete=True,
        accounting_complete=True,
        artifacts_complete=True,
        unexpected_jobs=unexpected,
        output_bytes=output_bytes,
        root=str(Path(root).resolve()),
        cpu_partition=cpu_partition,
        jobs=observed_jobs
    )


def read_existing_receipts(records_dir):
    """Read verified receipts from records directory."""
    records_dir = Path(records_dir)
    receipts = {}
    if not records_dir.is_dir():
        return receipts
    for spec in allocations():
        receipt_file = records_dir / f'{spec["key"]}.receipt.json'
        if receipt_file.is_file():
            receipts[spec['key']] = json.loads(receipt_file.read_text())
    return receipts


def run_submission_step(root, user=None, cpu_partition='main',
                        submit_fn=None, squeue_fn=query_squeue, sacct_fn=query_sacct):
    """Execute one serial coordination step using submit_one."""
    if user is None:
        user = os.environ.get('WLT_CLUSTER_USER', os.environ.get('USER', 'cluster-user'))
    root = Path(root).resolve()
    records_dir = root / 'records'
    records_dir.mkdir(parents=True, exist_ok=True)

    plan_path = root / 'plan.json'
    require(plan_path.is_file(), f'Pinned plan file not found: {plan_path}')
    plan_sha256 = digest(plan_path)

    runner_script = root / 'reproduction_runner.sh'
    require(runner_script.is_file(), f'Runner script not found: {runner_script}')

    def live_reconcile():
        current_receipts = read_existing_receipts(records_dir)
        return build_reconciliation(root, current_receipts, user, cpu_partition,
                                    squeue_fn=squeue_fn, sacct_fn=sacct_fn)

    def live_verify_launch(spec, observation):
        return sbatch_command(spec, runner_script, observation['root'], observation['cpu_partition'])

    def default_submit(argv):
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=30, cwd=root)
        require(proc.returncode == 0, f'sbatch failed (code {proc.returncode}): {proc.stderr}')
        return proc.stdout

    real_submit = submit_fn if submit_fn is not None else default_submit

    result = submit_one(
        records=records_dir,
        plan_path=plan_path,
        plan_sha256=plan_sha256,
        reconcile=live_reconcile,
        verify_launch=live_verify_launch,
        submit=real_submit
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=None,
                        help='Canonical evaluation root (default: cwd)')
    parser.add_argument('--user', default=os.environ.get('WLT_CLUSTER_USER', os.environ.get('USER', 'cluster-user')),
                        help='cluster Slurm username (default: $WLT_CLUSTER_USER, $USER, or cluster-user)')
    parser.add_argument('--partition', default='main',
                        help='CPU partition for scoring (default: main)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Reconcile status without submitting')

    args = parser.parse_args(argv)
    root = (args.root if args.root is not None else Path.cwd()).resolve()

    if args.dry_run:
        receipts = read_existing_receipts(root / 'records')
        obs = build_reconciliation(root, receipts, args.user, args.partition)
        decision = choose_next(receipts, obs, time.time())
        print(json.dumps(dict(decision=decision, observation=obs), indent=2))
        return 0

    result = run_submission_step(root, user=args.user, cpu_partition=args.partition)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] in ('WAIT', 'COMPLETE_REVIEW') else 1


if __name__ == '__main__':
    sys.exit(main())
