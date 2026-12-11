"""Tests for the cluster serial evaluation coordinator."""
import json
import os
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/slurm'))
import reproduction_coordinator as coordinator
from reproduction_serial import allocations, digest


def test_measure_output_bytes(tmp_path):
    (tmp_path / 'file1.bin').write_bytes(b'a' * 100)
    (tmp_path / 'subdir').mkdir()
    (tmp_path / 'subdir' / 'file2.bin').write_bytes(b'b' * 250)
    (tmp_path / 'link.bin').symlink_to(tmp_path / 'file1.bin')

    total = coordinator.measure_output_bytes(tmp_path)
    assert total == 350


def test_build_reconciliation_empty(tmp_path):
    def fake_squeue(user):
        return {}

    def fake_sacct(user, start_date='2026-10-23', timeout=15):
        return {}

    receipts = {}
    obs = coordinator.build_reconciliation(
        tmp_path, receipts, 'testuser', 'main',
        squeue_fn=fake_squeue, sacct_fn=fake_sacct
    )

    assert obs['queue_complete'] is True
    assert obs['accounting_complete'] is True
    assert obs['artifacts_complete'] is True
    assert obs['unexpected_jobs'] == []
    assert obs['jobs'] == {}
    assert obs['cpu_partition'] == 'main'


def test_build_reconciliation_unexpected_job(tmp_path):
    def fake_squeue(user):
        return {'99999': dict(state='RUNNING', name='wlt-untracked')}

    def fake_sacct(user, start_date='2026-10-23', timeout=15):
        return {}

    receipts = {}
    obs = coordinator.build_reconciliation(
        tmp_path, receipts, 'testuser', 'main',
        squeue_fn=fake_squeue, sacct_fn=fake_sacct
    )

    assert obs['unexpected_jobs'] == ['99999']


def test_build_reconciliation_completed_job_with_artifacts(tmp_path):
    spec = allocations()[0]
    key = spec['key']
    jid = '12345'
    receipts = {key: dict(job_id=jid, allocation=spec)}

    attempts_dir = tmp_path / 'attempts'
    attempt_dir = attempts_dir / f'{key}_{jid}'
    attempt_dir.mkdir(parents=True)
    inv = attempt_dir / 'inventory.json'
    inv.write_text('{"test": 1}')
    inv_sha = digest(inv)

    (attempt_dir / 'verified.json').write_text(json.dumps(dict(
        complete=True,
        inventory=str(inv),
        inventory_sha256=inv_sha
    )))

    def fake_squeue(user):
        return {}

    def fake_sacct(user, start_date='2026-10-23', timeout=15):
        return {jid: dict(name=f'wlt-{key}', state='COMPLETED', exit_code='0:0')}

    obs = coordinator.build_reconciliation(
        tmp_path, receipts, 'testuser', 'main',
        squeue_fn=fake_squeue, sacct_fn=fake_sacct
    )

    assert key in obs['jobs']
    assert obs['jobs'][key]['queued'] is False
    assert obs['jobs'][key]['state'] == 'COMPLETED'
    assert obs['jobs'][key]['exit_code'] == '0:0'
    assert obs['jobs'][key]['artifacts_verified'] is True


def test_run_submission_step_submits_first_allocation(tmp_path):
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(dict(test='plan')))

    runner_script = tmp_path / 'reproduction_runner.sh'
    runner_script.write_text('#!/bin/bash\n')

    submitted_calls = []

    def fake_submit(argv):
        submitted_calls.append(argv)
        return '13329999\n'

    def fake_squeue(user):
        return {}

    def fake_sacct(user, start_date='2026-10-23', timeout=15):
        return {}

    result = coordinator.run_submission_step(
        tmp_path, user='testuser', cpu_partition='main',
        submit_fn=fake_submit, squeue_fn=fake_squeue, sacct_fn=fake_sacct
    )

    assert result['status'] == 'WAIT'
    assert result['receipt']['job_id'] == '13329999'
    assert result['receipt']['allocation']['key'] == 'generation_00'

    assert len(submitted_calls) == 1
    argv = submitted_calls[0]
    assert 'sbatch' in argv
    assert '--partition=gpu' in argv
    assert '--gres=gpu:v100:1' in argv
    assert argv[-1] == 'generation_00'

    # Check that intent and receipt were written to records
    records_dir = tmp_path / 'records'
    assert (records_dir / 'generation_00.intent.json').is_file()
    assert (records_dir / 'generation_00.receipt.json').is_file()


def test_run_submission_step_waits_when_active(tmp_path):
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(dict(test='plan')))

    runner_script = tmp_path / 'reproduction_runner.sh'
    runner_script.write_text('#!/bin/bash\n')

    submitted_calls = []

    def fake_submit(argv):
        submitted_calls.append(argv)
        return '13329999\n'

    def fake_squeue_empty(user):
        return {}

    def fake_sacct_empty(user, start_date='2026-10-23', timeout=15):
        return {}

    # First step submits generation_00
    res1 = coordinator.run_submission_step(
        tmp_path, user='testuser', cpu_partition='main',
        submit_fn=fake_submit, squeue_fn=fake_squeue_empty, sacct_fn=fake_sacct_empty
    )
    assert res1['status'] == 'WAIT'
    assert len(submitted_calls) == 1

    # Second step while generation_00 is in queue
    def fake_squeue_running(user):
        return {'13329999': dict(state='RUNNING', name='wlt-generation_00')}

    res2 = coordinator.run_submission_step(
        tmp_path, user='testuser', cpu_partition='main',
        submit_fn=fake_submit, squeue_fn=fake_squeue_running, sacct_fn=fake_sacct_empty
    )
    assert res2['status'] == 'WAIT'
    assert 'remains pending/running' in res2['reason']
    assert len(submitted_calls) == 1  # No second submission


def test_run_submission_step_advances_after_completion(tmp_path):
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(dict(test='plan')))

    runner_script = tmp_path / 'reproduction_runner.sh'
    runner_script.write_text('#!/bin/bash\n')

    submitted_calls = []

    def fake_submit(argv):
        submitted_calls.append(argv)
        return str(1000 + len(submitted_calls)) + '\n'

    def fake_squeue_empty(user):
        return {}

    def fake_sacct_empty(user, start_date='2026-10-23', timeout=15):
        return {}

    # 1. Submit generation_00
    coordinator.run_submission_step(
        tmp_path, user='testuser', cpu_partition='main',
        submit_fn=fake_submit, squeue_fn=fake_squeue_empty, sacct_fn=fake_sacct_empty
    )

    # 2. Simulate completion of generation_00 with verified artifacts
    attempts_dir = tmp_path / 'attempts'
    attempt0 = attempts_dir / 'generation_00_1001'
    attempt0.mkdir(parents=True)
    inv = attempt0 / 'inventory.json'
    inv.write_text('{"outputs": 1}')
    (attempt0 / 'verified.json').write_text(json.dumps(dict(
        complete=True,
        inventory=str(inv),
        inventory_sha256=digest(inv)
    )))

    def fake_sacct_completed(user, start_date='2026-10-23', timeout=15):
        return {'1001': dict(name='wlt-generation_00', state='COMPLETED', exit_code='0:0')}

    # 3. Next step should submit generation_01!
    res = coordinator.run_submission_step(
        tmp_path, user='testuser', cpu_partition='main',
        submit_fn=fake_submit, squeue_fn=fake_squeue_empty, sacct_fn=fake_sacct_completed
    )

    assert res['status'] == 'WAIT'
    assert res['receipt']['job_id'] == '1002'
    assert res['receipt']['allocation']['key'] == 'generation_01'
    assert len(submitted_calls) == 2


def test_build_reconciliation_multiple_attempts_resolved_by_jid(tmp_path):
    spec = allocations()[3]  # generation_03
    key = spec['key']
    jid = '13483190'
    receipts = {key: dict(job_id=jid, allocation=spec)}

    attempts_dir = tmp_path / 'attempts'
    # Create an older failed attempt
    failed_dir = attempts_dir / f'{key}_13483042'
    failed_dir.mkdir(parents=True)
    (failed_dir / 'result.json').write_text(json.dumps(dict(complete=False)))

    # Create the successful attempt
    success_dir = attempts_dir / f'{key}_{jid}'
    success_dir.mkdir(parents=True)
    inv = success_dir / 'inventory.json'
    inv.write_text('{"outputs": 4960}')
    inv_sha = digest(inv)

    (success_dir / 'verified.json').write_text(json.dumps(dict(
        complete=True,
        inventory=str(inv),
        inventory_sha256=inv_sha
    )))

    def fake_squeue(user):
        return {}

    def fake_sacct(user, start_date='2026-10-23', timeout=15):
        return {jid: dict(name=f'wlt-{key}', state='COMPLETED', exit_code='0:0')}

    obs = coordinator.build_reconciliation(
        tmp_path, receipts, 'testuser', 'main',
        squeue_fn=fake_squeue, sacct_fn=fake_sacct
    )

    assert obs['jobs'][key]['state'] == 'COMPLETED'
    assert obs['jobs'][key]['artifacts_verified'] is True

