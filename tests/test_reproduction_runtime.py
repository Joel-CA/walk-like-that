"""Runtime resource, fixed-command, failure and scoring handoff contracts."""
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/slurm'))
import reproduction_runtime as runtime


def allocation(spec, now=None):
    now = time.time() if now is None else now
    end = dt.datetime.fromtimestamp(now+spec['seconds']).isoformat()
    gpu = ',gres/gpu=1,gres/gpu:v100=1' if spec['gpus'] else ''
    limit = '12:00:00' if spec['gpus'] else '08:00:00'
    return (f'JobId=123 JobState=RUNNING NumNodes=1 NumCPUs=4 NumTasks=1 '
            f'TimeLimit={limit} AllocTRES=cpu=4,mem=32G{gpu} EndTime={end}')


@pytest.mark.parametrize('spec', runtime.allocations())
def test_resource_deadline(spec):
    assert runtime.allocation_deadline(allocation(spec, 1000), '123', spec,
                                      now=1000, monotonic=10) == 10+spec['seconds']-60
    assert runtime.allocation_deadline(allocation(spec, 1000), '123', spec,
                                      now=2000, monotonic=10) == 10+spec['seconds']-1060


@pytest.mark.parametrize('old,new', [('JobId=123', 'JobId=124'), ('RUNNING', 'PENDING'),
    ('NumNodes=1', 'NumNodes=2'), ('NumCPUs=4', 'NumCPUs=8'), ('NumTasks=1', 'NumTasks=2'),
    ('12:00:00', '13:00:00'), ('32G', '64G'), ('v100=1', 'a100=1'), ('gres/gpu=1', 'gres/gpu=2')])
def test_reject_resource_changes(old, new):
    spec = runtime.allocations()[0]
    with pytest.raises(ValueError):
        runtime.allocation_deadline(allocation(spec).replace(old, new), '123', spec)


def test_cpu_rejects_gpu_and_expired():
    spec = runtime.allocations()[-1]
    with pytest.raises(ValueError):
        runtime.allocation_deadline(allocation(spec).replace('mem=32G', 'mem=32G,gres/gpu=1'), '123', spec)
    with pytest.raises(ValueError):
        runtime.allocation_deadline(allocation(spec, 0), '123', spec, now=spec['seconds']-30)


def plan(tmp_path):
    return dict(snapshot=str(tmp_path), generation={k: k for k in
        ('checkpoint', 'data', 'data_manifest', 'schedule', 'classifier', 'classifier_acceptance')},
        scoring=dict(shards=[dict(root=str(tmp_path/f'shard{i}'), inventory=str(tmp_path/f'inv{i}'))
                             for i in range(10)]))


@pytest.mark.parametrize('index', range(10))
def test_exact_fixed_shard_commands(tmp_path, monkeypatch, index):
    spec = runtime.allocations()[index]
    seen = []
    def child(argv, **kwargs):
        assert kwargs['deadline'] > time.monotonic()
        assert kwargs['cwd'] == tmp_path
        assert os.environ['PYTHONPATH'] == str(tmp_path)
        seen.append(argv)
    def audit(p, s, output, deadline):
        assert s == spec and output == tmp_path/'attempt/outputs'
        inv = tmp_path/'inventory.json'; inv.write_text('{}')
        return dict(complete=True, counts={'single':10, 'transition':4950},
                    inventory=str(inv), inventory_sha256=runtime.digest(inv))
    monkeypatch.setattr(runtime, 'run_child', child)
    before = dict(os.environ)
    result = runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', allocation(spec), '123',
                             verify=lambda *a: None, storage=lambda *a: None, audit=audit)
    assert result['complete'] and dict(os.environ) == before
    for argv, shard in zip(seen, spec['specs']):
        for k in ('kind', 'start', 'count'):
            assert argv[argv.index('--'+k)+1] == str(shard[k])
        assert argv[-2:] == ['--device', 'cuda']
    assert len(seen) == 2
    assert json.loads((tmp_path/'attempt/result.json').read_text()) == result
    with pytest.raises(FileExistsError):
        runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', allocation(spec), '123',
                        verify=lambda *a: None, storage=lambda *a: None, audit=audit)


@pytest.mark.parametrize('failure', ['verify', 'storage', 'single', 'transition', 'audit', 'incomplete', 'hash'])
def test_failure_retained_no_retry(tmp_path, monkeypatch, failure):
    seen = []
    def check(name):
        seen.append(name)
        if name == failure:
            raise InterruptedError('injected failure')
    def child(argv, **kw): check(kw['name'])
    def audit(*args):
        check('audit')
        path = tmp_path/'inv'; path.write_text('{}')
        return dict(complete=failure != 'incomplete', counts={'single':10, 'transition':4950},
                    inventory=str(path), inventory_sha256='bad' if failure == 'hash' else runtime.digest(path))
    monkeypatch.setattr(runtime, 'run_child', child)
    spec = runtime.allocations()[0]
    result = runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', allocation(spec), '123',
        verify=lambda *a: check('verify'), storage=lambda *a: check('storage'), audit=audit)
    assert result['status'] == 'failed' and not result['complete']
    assert seen.count('single') <= 1 and seen.count('transition') <= 1
    assert json.loads((tmp_path/'attempt/result.json').read_text()) == result


@pytest.mark.parametrize('damage', [None, 'count', 'duplicate_root', 'duplicate_inventory', 'score_failed'])
def test_cpu_scoring_handoff(tmp_path, monkeypatch, damage):
    p = plan(tmp_path)
    if damage == 'count': p['scoring']['shards'].pop()
    if damage in ('duplicate_root', 'duplicate_inventory'):
        k = 'root' if damage == 'duplicate_root' else 'inventory'
        p['scoring']['shards'][1][k] = p['scoring']['shards'][0][k]
    seen = []
    def score(scoring_plan, attempt, seconds):
        seen.append(scoring_plan)
        assert attempt == tmp_path/'attempt/scoring' and 0 < seconds <= 28740
        return dict(status='failed' if damage else 'completed', complete=damage is None)
    monkeypatch.setattr(runtime.reproduction_scoring, 'execute', score)
    monkeypatch.setattr(runtime, 'run_child', lambda *a, **k: pytest.fail('CPU generation'))
    spec = runtime.allocations()[-1]
    result = runtime.execute(p, spec['key'], tmp_path/'attempt', allocation(spec), '123',
        verify=lambda *a: None, storage=lambda *a: None, audit=lambda *a: pytest.fail('CPU shard audit'))
    assert result['complete'] == (damage is None)
    assert len(seen) == (1 if damage in (None, 'score_failed') else 0)


def test_deadline_expires_in_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'allocation_deadline', lambda *a: time.monotonic()-1)
    spec = runtime.allocations()[0]
    result = runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', '', '123',
        verify=lambda *a: None, storage=lambda *a: pytest.fail('expired'), audit=lambda *a: None)
    assert result['status'] == 'failed' and 'TimeoutError' in result['error']


def test_real_child_timeout_retains_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'allocation_deadline', lambda *a: time.monotonic()+0.3)
    monkeypatch.setattr(runtime, 'generation_command',
                        lambda *a: [sys.executable, '-c', 'import time; time.sleep(30)'])
    spec = runtime.allocations()[0]
    result = runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', '', '123',
        verify=lambda *a: None, storage=lambda *a: None,
        audit=lambda *a: pytest.fail('audit after timeout'))
    assert result['status'] == 'failed' and 'TimeoutExpired' in result['error']
    timing = json.loads((tmp_path/'attempt/single.timing.json').read_text())
    assert timing['status'] == 'failed' and timing['elapsed_seconds'] < 5
    assert not (tmp_path/'attempt/transition.timing.json').exists()
