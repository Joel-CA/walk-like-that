"""Tests for the live Slurm allocation entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/slurm'))
import reproduction_entrypoint as entrypoint
from reproduction_serial import allocations, OUTPUT_LIMIT


def synthetic_allocation(spec, job_id='12345'):
    end = time.time() + spec['seconds']
    gpu = ',gres/gpu=1,gres/gpu:v100=1' if spec['gpus'] else ''
    limit = '12:00:00' if spec['gpus'] else '08:00:00'
    import datetime as dt
    end_iso = dt.datetime.fromtimestamp(end).isoformat()
    return (f'JobId={job_id} JobState=RUNNING NumNodes=1 NumCPUs=4 NumTasks=1 '
            f'TimeLimit={limit} AllocTRES=cpu=4,mem=32G{gpu} EndTime={end_iso}')


def test_sanitize_sbatch_environment(monkeypatch):
    monkeypatch.setenv('SBATCH_TIMELIMIT', '12:00:00')
    monkeypatch.setenv('SBATCH_PARTITION', 'gpu')
    monkeypatch.setenv('OTHER_ENV_VAR', 'preserve_me')
    removed = entrypoint.sanitize_sbatch_environment()
    assert removed == {'SBATCH_TIMELIMIT': '12:00:00', 'SBATCH_PARTITION': 'gpu'}
    assert 'SBATCH_TIMELIMIT' not in os.environ
    assert 'SBATCH_PARTITION' not in os.environ
    assert os.environ.get('OTHER_ENV_VAR') == 'preserve_me'


def test_query_raw_allocation_success(monkeypatch):
    def fake_run(argv, **kwargs):
        assert argv == ['scontrol', 'show', 'job', '-o', '99999']
        assert kwargs.get('timeout') == 15
        return subprocess.CompletedProcess(argv, 0, stdout='JobId=99999 JobState=RUNNING\n', stderr='')
    monkeypatch.setattr(subprocess, 'run', fake_run)
    result = entrypoint.query_raw_allocation('99999')
    assert result == 'JobId=99999 JobState=RUNNING'


def test_query_raw_allocation_failure(monkeypatch):
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, stdout='', stderr='slurm_load_jobs error')
    monkeypatch.setattr(subprocess, 'run', fake_run)
    with pytest.raises(ValueError, match='scontrol failed'):
        entrypoint.query_raw_allocation('99999')

    with pytest.raises(ValueError, match='Invalid job ID'):
        entrypoint.query_raw_allocation('not_a_number')


def test_entrypoint_rejects_unknown_key(tmp_path):
    with pytest.raises(ValueError, match='Unknown allocation key'):
        entrypoint.run_entrypoint(['invalid_key', '--root', str(tmp_path)])


def test_entrypoint_rejects_missing_job_id(tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text('{}')
    with pytest.raises(ValueError, match='A valid numeric job ID is required'):
        entrypoint.run_entrypoint(['generation_00', '--root', str(tmp_path)])


def test_entrypoint_rejects_nonexistent_root(tmp_path):
    nonexistent = tmp_path / 'does_not_exist'
    with pytest.raises(ValueError, match='Evaluation root must be an existing canonical directory'):
        entrypoint.run_entrypoint(['generation_00', '--root', str(nonexistent), '--job-id', '12345'])


def test_entrypoint_rejects_nonexistent_plan(tmp_path):
    with pytest.raises(ValueError, match='Pinned plan file not found'):
        entrypoint.run_entrypoint(['generation_00', '--root', str(tmp_path), '--job-id', '12345'])


def test_entrypoint_rejects_preexisting_attempt(tmp_path):
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text('{}')
    attempt = tmp_path / 'attempts' / 'generation_00_12345'
    attempt.mkdir(parents=True)
    raw_alloc = synthetic_allocation(allocations()[0], '12345')
    with pytest.raises(ValueError, match='Attempt directory already exists'):
        entrypoint.run_entrypoint([
            'generation_00', '--root', str(tmp_path),
            '--job-id', '12345', '--raw-allocation', raw_alloc
        ])


def test_entrypoint_wires_execution_success(tmp_path, monkeypatch):
    plan_data = dict(test_key='test_value')
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text(json.dumps(plan_data))

    spec = allocations()[0]
    raw_alloc = synthetic_allocation(spec, '54321')

    executed_args = {}
    def mock_execute(plan, key, attempt, raw_allocation, job_id, *, verify, audit, storage):
        executed_args['plan'] = plan
        executed_args['key'] = key
        executed_args['attempt'] = attempt
        executed_args['raw_allocation'] = raw_allocation
        executed_args['job_id'] = job_id
        executed_args['verify'] = verify
        executed_args['audit'] = audit
        executed_args['storage'] = storage
        return dict(status='completed', complete=True, verification_sha256='abcd'*16)

    monkeypatch.setattr(entrypoint, 'execute', mock_execute)

    exit_code = entrypoint.run_entrypoint([
        'generation_00',
        '--root', str(tmp_path),
        '--job-id', '54321',
        '--raw-allocation', raw_alloc,
    ])

    assert exit_code == 0
    assert executed_args['key'] == 'generation_00'
    assert executed_args['job_id'] == '54321'
    assert executed_args['plan'] == plan_data
    assert executed_args['raw_allocation'] == raw_alloc
    assert executed_args['attempt'] == (tmp_path / 'attempts' / 'generation_00_54321').resolve()
    assert callable(executed_args['verify'])
    assert callable(executed_args['audit'])
    assert executed_args['storage'].root == tmp_path.resolve()
    assert executed_args['storage'].limit == OUTPUT_LIMIT


def test_entrypoint_wires_execution_failure(tmp_path, monkeypatch):
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text('{}')

    spec = allocations()[0]
    raw_alloc = synthetic_allocation(spec, '54321')

    def mock_execute(*args, **kwargs):
        return dict(status='failed', complete=False, error='Injected failure')

    monkeypatch.setattr(entrypoint, 'execute', mock_execute)

    exit_code = entrypoint.run_entrypoint([
        'generation_00',
        '--root', str(tmp_path),
        '--job-id', '54321',
        '--raw-allocation', raw_alloc,
    ])

    assert exit_code == 1


def test_entrypoint_raw_allocation_file(tmp_path, monkeypatch):
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text('{}')

    spec = allocations()[-1]  # scoring
    raw_alloc_text = synthetic_allocation(spec, '77777')
    raw_alloc_file = tmp_path / 'raw_allocation.txt'
    raw_alloc_file.write_text(raw_alloc_text)

    executed_args = {}
    def mock_execute(plan, key, attempt, raw_allocation, job_id, *, verify, audit, storage):
        executed_args['key'] = key
        executed_args['raw_allocation'] = raw_allocation
        return dict(status='completed', complete=True)

    monkeypatch.setattr(entrypoint, 'execute', mock_execute)

    exit_code = entrypoint.run_entrypoint([
        'scoring',
        '--root', str(tmp_path),
        '--job-id', '77777',
        '--raw-allocation', str(raw_alloc_file),
    ])

    assert exit_code == 0
    assert executed_args['key'] == 'scoring'
    assert executed_args['raw_allocation'] == raw_alloc_text


def test_entrypoint_scoring_shard_resolution_success(tmp_path, monkeypatch):
    plan_file = tmp_path / 'plan.json'
    plan_data = dict(scoring=dict(shards=[]))
    plan_file.write_text(json.dumps(plan_data))

    attempts_dir = tmp_path / 'attempts'
    attempts_dir.mkdir()

    for i in range(10):
        key = f'generation_{i:02d}'
        shard_dir = attempts_dir / f'{key}_100{i}'
        shard_dir.mkdir()
        (shard_dir / 'outputs').mkdir()
        inv = shard_dir / 'inventory.json'
        inv.write_text('{}')
        (shard_dir / 'verified.json').write_text(json.dumps(dict(
            complete=True,
            inventory=str(inv),
            inventory_sha256='hash' + str(i).zfill(60)
        )))

    spec = allocations()[-1]  # scoring
    raw_alloc = synthetic_allocation(spec, '88888')

    executed_args = {}
    def mock_execute(plan, key, attempt, raw_allocation, job_id, *, verify, audit, storage):
        executed_args['plan'] = plan
        executed_args['key'] = key
        return dict(status='completed', complete=True)

    monkeypatch.setattr(entrypoint, 'execute', mock_execute)

    exit_code = entrypoint.run_entrypoint([
        'scoring',
        '--root', str(tmp_path),
        '--job-id', '88888',
        '--raw-allocation', raw_alloc,
    ])

    assert exit_code == 0
    assert executed_args['key'] == 'scoring'
    shards = executed_args['plan']['scoring']['shards']
    assert len(shards) == 10
    for i, s in enumerate(shards):
        assert s['key'] == f'generation_{i:02d}'
        assert s['root'] == str((attempts_dir / f'generation_{i:02d}_100{i}' / 'outputs').resolve())
        assert s['inventory'] == str((attempts_dir / f'generation_{i:02d}_100{i}' / 'inventory.json').resolve())
        assert s['inventory_sha256'] == 'hash' + str(i).zfill(60)


@pytest.mark.parametrize('damage', ['missing_shard', 'incomplete_shard', 'duplicate_shard', 'missing_inventory'])
def test_entrypoint_scoring_shard_resolution_failures(tmp_path, monkeypatch, damage):
    plan_file = tmp_path / 'plan.json'
    plan_data = dict(scoring=dict(shards=[]))
    plan_file.write_text(json.dumps(plan_data))

    attempts_dir = tmp_path / 'attempts'
    attempts_dir.mkdir()

    for i in range(10):
        if damage == 'missing_shard' and i == 5:
            continue
        key = f'generation_{i:02d}'
        shard_dir = attempts_dir / f'{key}_100{i}'
        shard_dir.mkdir()
        (shard_dir / 'outputs').mkdir()
        inv = shard_dir / 'inventory.json'
        inv.write_text('{}')
        is_complete = not (damage == 'incomplete_shard' and i == 3)
        (shard_dir / 'verified.json').write_text(json.dumps(dict(
            complete=is_complete,
            inventory=str(inv if damage != 'missing_inventory' or i != 4 else shard_dir / 'nonexistent.json'),
            inventory_sha256='hash' + str(i).zfill(60)
        )))

    if damage == 'duplicate_shard':
        dup = attempts_dir / 'generation_02_99999'
        dup.mkdir()

    spec = allocations()[-1]
    raw_alloc = synthetic_allocation(spec, '88888')

    monkeypatch.setattr(entrypoint, 'execute', lambda *a, **k: dict(status='completed', complete=True))

    with pytest.raises(ValueError):
        entrypoint.run_entrypoint([
            'scoring',
            '--root', str(tmp_path),
            '--job-id', '88888',
            '--raw-allocation', raw_alloc,
        ])
