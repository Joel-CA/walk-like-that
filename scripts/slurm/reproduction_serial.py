"""Serial full-evaluation submission mechanics; no live adapter or retry loop.

The trusted adapter must reconcile scheduler AND artifacts, verify the pinned
bundle/prelaunch gates, and run this coordinator on the one shared submission
filesystem. An intent without a receipt always needs read-only reconciliation.
"""
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time

from reproduction_pilot import digest


OUTPUT_LIMIT = 100 * 1024**3


def require(value, message):
    if not value:
        raise ValueError(message)


def allocations():
    return [dict(key=f'generation_{i:02d}', kind='generation', cpus=4, memory='32G',
                 seconds=43200, gpus=1, specs=[dict(kind='single', start=10*i, count=10),
                 dict(kind='transition', start=4950*i, count=4950)]) for i in range(10)] + [
        dict(key='scoring', kind='scoring', cpus=4, memory='32G', seconds=28800, gpus=0, specs=[])]


def exclusive_json(path, value):
    """Retain even a partial record on interruption; fsync parent before sbatch."""
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_observation(observed, now):
    stamp = observed['checked_at']
    require(isinstance(stamp, (int, float)) and math.isfinite(stamp) and 0 <= now-stamp <= 60,
            'Reconciliation is stale or from the future')
    require(observed['queue_complete'] is True and observed['accounting_complete'] is True,
            'Scheduler reconciliation incomplete')
    require(observed['artifacts_complete'] is True, 'Artifact reconciliation incomplete')
    require(observed['unexpected_jobs'] == [], 'Unexpected evaluation jobs require review')
    require(type(observed['output_bytes']) is int and 0 <= observed['output_bytes'] <= OUTPUT_LIMIT,
            'Output allowance exceeded or invalid')


def choose_next(receipts, observed, now):
    """Pure reducer: one next allocation, WAIT, HUMAN, or COMPLETE_REVIEW.

    observed.jobs maps allocation keys to independently reconciled scheduler and
    artifact evidence, not guessed states derived from queue disappearance.
    """
    validate_observation(observed, now)
    specs = allocations()
    keys = [a['key'] for a in specs]
    require(set(receipts) <= set(keys) and set(observed['jobs']) <= set(keys), 'Unknown allocation')
    seen_ids = set()
    for i, spec in enumerate(specs):
        key = spec['key']
        receipt = receipts.get(key)
        job = observed['jobs'].get(key)
        if receipt is None:
            require(job is None, 'Unreceipted scheduler job or partial outputs')
            require(not any(k in receipts or k in observed['jobs'] for k in keys[i+1:]),
                    'Nonserial submission records')
            return dict(status='READY', allocation=spec)
        job_id = receipt['job_id']
        require(isinstance(job_id, str) and re.fullmatch(r'[1-9][0-9]*', job_id), 'Invalid job ID')
        require(job_id not in seen_ids, 'Duplicate scheduler job ID')
        seen_ids.add(job_id)
        require(receipt['allocation'] == spec, 'Receipt exceeds approved allocation')
        if job is None:
            return dict(status='HUMAN', reason='Receipt has no reconciled scheduler/artifact evidence')
        require(job['job_id'] == job_id, 'Scheduler job identity mismatch')
        if job['queued']:
            require(not any(k in receipts or k in observed['jobs'] for k in keys[i+1:]),
                    'Later allocation exists while predecessor is queued')
            return dict(status='WAIT', reason=f'{key} remains pending/running')
        if job['state'] != 'COMPLETED' or job['exit_code'] != '0:0':
            return dict(status='HUMAN', reason=f'{key} failed or completion is unknown; no retry')
        if job['artifacts_verified'] is not True:
            return dict(status='HUMAN', reason=f'{key} lacks verified complete output coverage')
    return dict(status='COMPLETE_REVIEW', reason='All allocations verified; scientific review still required')


def sbatch_command(spec, script, root, cpu_partition):
    require(spec in allocations(), 'Unapproved allocation')
    require(Path(script).is_absolute() and Path(root).is_absolute(), 'Absolute staged paths required')
    require(bool(cpu_partition) and re.fullmatch(r'[A-Za-z0-9_-]+', cpu_partition), 'Invalid CPU partition')
    args = ['sbatch', '--parsable', '--no-requeue', '--nodes=1', '--ntasks=1', '--cpus-per-task=4',
            '--mem=32G', '--time='+('12:00:00' if spec['gpus'] else '08:00:00'),
            '--partition='+('gpu' if spec['gpus'] else cpu_partition),
            '--job-name=wlt-'+spec['key'], '--chdir='+str(root),
            '--output='+str(Path(root)/(spec['key']+'_%j.log')), '--signal=B:USR1@60']
    args += ['--gres=gpu:v100:1'] if spec['gpus'] else ['--gres=none']
    # No arrays, dependencies, chaining or retries; runtime gets one explicit key.
    return args + [str(script), spec['key']]


def submit_one(records, plan_path, plan_sha256, reconcile, verify_launch, submit, *, now=time.time):
    """Exactly one attempt, with injected bounded site adapters (never called here live).

    reconcile() reads queue/accounting, receipts and partial outputs afresh under
    the global lock. verify_launch(spec, observation) checks concrete source/input,
    runtime, quota/storage and resource gates and returns the exact sbatch argv.
    submit(argv) makes ONE bounded sbatch call and returns raw stdout; errors and
    ambiguous replies retain intent permanently. Callers must not remove intents.
    """
    records = Path(records)
    records.mkdir(parents=True, exist_ok=True)
    with (records/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(digest(plan_path) == plan_sha256, 'Pinned execution plan changed')
        receipts = {}
        allowed = {'coordinator.lock'}
        for spec in allocations():
            key = spec['key']
            intent, receipt = records/(key+'.intent.json'), records/(key+'.receipt.json')
            allowed.update((intent.name, receipt.name))
            if intent.exists() and not receipt.exists():
                return dict(status='HUMAN', reason=f'{key}: uncertain prior submission; reconcile, never retry')
            if receipt.exists():
                require(intent.exists(), 'Receipt without intent')
                value = json.loads(receipt.read_text())
                prior = json.loads(intent.read_text())
                require(value['intent_sha256'] == digest(intent) and
                        prior['plan_sha256'] == plan_sha256 and prior['allocation'] == spec,
                        'Submission record identity mismatch')
                receipts[key] = value
        require({p.name for p in records.iterdir()} <= allowed, 'Unexpected submission records')
        observation = reconcile()
        decision = choose_next(receipts, observation, now())
        if decision['status'] != 'READY':
            return decision
        spec = decision['allocation']
        argv = verify_launch(spec, observation)
        # Adapter cannot silently alter resource ceilings, key or command shape.
        require(argv == sbatch_command(spec, argv[-2], observation['root'], observation['cpu_partition']),
                'Submission argv differs from approved shape')
        validate_observation(observation, now())
        require(digest(plan_path) == plan_sha256, 'Plan changed during prelaunch')
        key = spec['key']
        intent = records/(key+'.intent.json')
        exclusive_json(intent, dict(allocation=spec, plan_sha256=plan_sha256, argv=argv,
            checked_at=observation['checked_at'], utc=dt.datetime.now(dt.timezone.utc).isoformat()))
        try:
            stdout = submit(argv)
            require(isinstance(stdout, str) and re.fullmatch(r'[1-9][0-9]*\n?', stdout),
                    'Ambiguous sbatch response; reconcile without retry')
            receipt = dict(job_id=stdout.strip(), allocation=spec, intent_sha256=digest(intent))
            exclusive_json(records/(key+'.receipt.json'), receipt)
        except BaseException as exc:
            return dict(status='HUMAN', reason=f'Submission uncertain; intent retained: {type(exc).__name__}: {exc}')
        return dict(status='WAIT', receipt=receipt, reason='Submitted once; reconcile before any next allocation')
