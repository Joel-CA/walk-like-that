"""Serial scheduling, durable ambiguity and approved budget regressions."""
import copy
import fcntl
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/slurm'))
import reproduction_serial as serial


def observation():
    return dict(checked_at=1000, queue_complete=True, accounting_complete=True,
                artifacts_complete=True, unexpected_jobs=[], output_bytes=0, jobs={},
                root='/remote/evaluation', cpu_partition='main')


def completed(n):
    receipts, obs = {}, observation()
    for i, spec in enumerate(serial.allocations()[:n]):
        jid = str(100+i)
        receipts[spec['key']] = dict(job_id=jid, allocation=spec)
        obs['jobs'][spec['key']] = dict(job_id=jid, queued=False, state='COMPLETED',
                                      exit_code='0:0', artifacts_verified=True)
    return receipts, obs


def test_exact_coverage_and_budget():
    specs = serial.allocations()
    assert len(specs) == 11
    assert sum(s['gpus']*s['seconds'] for s in specs) == 120*3600
    assert specs[-1]['seconds']*specs[-1]['cpus'] == 32*3600
    for kind, count in [('single', 100), ('transition', 49500)]:
        indices = [j for s in specs for r in s['specs'] if r['kind'] == kind
                   for j in range(r['start'], r['start']+r['count'])]
        assert indices == list(range(count))


@pytest.mark.parametrize('n', range(12))
def test_serial_progress(n):
    receipts, obs = completed(n)
    result = serial.choose_next(receipts, obs, 1001)
    if n == 11:
        assert result['status'] == 'COMPLETE_REVIEW'
    else:
        assert result == dict(status='READY', allocation=serial.allocations()[n])


@pytest.mark.parametrize('damage', ['queued', 'failed', 'missing_accounting', 'bad_exit', 'partial'])
def test_never_advance_without_completion(damage):
    receipts, obs = completed(1)
    job = obs['jobs']['generation_00']
    if damage == 'queued': job['queued'] = True
    elif damage == 'failed': job['state'] = 'TIMEOUT'
    elif damage == 'missing_accounting': job['state'] = ''
    elif damage == 'bad_exit': job['exit_code'] = '1:0'
    else: job['artifacts_verified'] = False
    result = serial.choose_next(receipts, obs, 1001)
    assert result['status'] == ('WAIT' if damage == 'queued' else 'HUMAN')


@pytest.mark.parametrize('damage', ['stale', 'future', 'queue', 'accounting', 'artifacts', 'unexpected',
                                  'storage', 'gap', 'orphan', 'duplicate', 'resources', 'identity'])
def test_fail_closed(damage):
    receipts, obs = completed(2)
    if damage == 'stale': obs['checked_at'] = 939
    elif damage == 'future': obs['checked_at'] = 1002
    elif damage in ('queue', 'accounting', 'artifacts'): obs[damage+'_complete'] = False
    elif damage == 'unexpected': obs['unexpected_jobs'] = ['123']
    elif damage == 'storage': obs['output_bytes'] = serial.OUTPUT_LIMIT+1
    elif damage == 'gap':
        receipts.pop('generation_00'); obs['jobs'].pop('generation_00')
    elif damage == 'orphan': receipts.pop('generation_00')
    elif damage == 'duplicate': receipts['generation_01']['job_id'] = '100'
    elif damage == 'resources': receipts['generation_00']['allocation']['gpus'] = 2
    else: obs['jobs']['generation_00']['job_id'] = '999'
    with pytest.raises(ValueError): serial.choose_next(receipts, obs, 1001)


@pytest.fixture
def harness(tmp_path):
    plan = tmp_path/'plan.json'; plan.write_text('{}')
    records = tmp_path/'records'
    obs = observation()
    calls = []
    def submit(argv):
        # The intent must be durable and readable before external mutation.
        intent = json.loads((records/'generation_00.intent.json').read_text())
        assert intent['argv'] == argv
        calls.append(argv)
        return '123\n'
    args = dict(records=records, plan_path=plan, plan_sha256=serial.digest(plan),
                reconcile=lambda: copy.deepcopy(obs),
                verify_launch=lambda s,o: serial.sbatch_command(s, '/remote/run.slurm', o['root'], o['cpu_partition']),
                submit=submit, now=lambda:1001)
    return args, calls, obs


def test_one_submission_and_no_retry(harness):
    args, calls, obs = harness
    result = serial.submit_one(**args)
    assert result['status'] == 'WAIT' and len(calls) == 1
    assert json.loads((args['records']/'generation_00.receipt.json').read_text()) == result['receipt']
    # Queue disappearance alone cannot advance or resubmit.
    assert serial.submit_one(**args)['status'] == 'HUMAN'
    obs['jobs']['generation_00'] = dict(job_id='123', queued=True)
    assert serial.submit_one(**args)['status'] == 'WAIT'
    assert len(calls) == 1


@pytest.mark.parametrize('answer', [None, '', '123;cluster\n', 'warning\n123\n'])
def test_ambiguous_submission_permanently_blocks(harness, answer):
    args, calls, _ = harness
    def uncertain(argv):
        calls.append(argv)
        if answer is None: raise TimeoutError('ack lost')
        return answer
    args['submit'] = uncertain
    assert serial.submit_one(**args)['status'] == 'HUMAN'
    assert (args['records']/'generation_00.intent.json').exists()
    assert not (args['records']/'generation_00.receipt.json').exists()
    assert serial.submit_one(**args)['status'] == 'HUMAN'
    assert len(calls) == 1


def test_global_lock(harness):
    args, calls, _ = harness
    args['records'].mkdir()
    with (args['records']/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError): serial.submit_one(**args)
    assert calls == []


@pytest.mark.parametrize('damage', ['plan', 'argv', 'preflight', 'stale', 'receipt'])
def test_gates_before_submission(harness, damage):
    args, calls, obs = harness
    if damage == 'plan': args['plan_path'].write_text('{"changed":true}')
    elif damage == 'argv': args['verify_launch'] = lambda s,o: ['sbatch', '/remote/run.slurm', '--array=0-9']
    elif damage == 'preflight':
        def fail(s,o): raise ValueError('quota unavailable')
        args['verify_launch'] = fail
    elif damage == 'stale':
        ticks = iter([1001, 1100]); args['now'] = lambda: next(ticks)
    else:
        serial.submit_one(**args)
        calls.clear()
        path = args['records']/'generation_00.receipt.json'
        receipt = json.loads(path.read_text()); receipt['intent_sha256'] = 'bad'
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError): serial.submit_one(**args)
    assert calls == []


def test_cpu_no_gpu_and_generation_no_array():
    for spec in serial.allocations():
        args = serial.sbatch_command(spec, '/bundle/run.slurm', '/outputs', 'main')
        assert '--no-requeue' in args
        assert not any('--array' in a or '--dependency' in a for a in args)
        assert ('--gres=gpu:v100:1' if spec['gpus'] else '--gres=none') in args
        assert args[-1] == spec['key']
