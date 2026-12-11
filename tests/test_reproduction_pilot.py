"""Orchestration tests use tiny subprocesses/fake artifacts, never model generation."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


SPEC = importlib.util.spec_from_file_location('pilot', Path(__file__).parents[1] / 'scripts/slurm/reproduction_pilot.py')
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def allocation(**changes):
    values = dict(JobId='123', JobState='RUNNING', NumNodes='1', NumCPUs='4', TimeLimit='01:00:00',
                  AllocTRES='cpu=4,mem=32G,node=1,gres/gpu=1,gres/gpu:v100=1',
                  EndTime=dt.datetime.fromtimestamp(time.time() + 3600).isoformat())
    values.update(changes)
    return ' '.join(f'{k}={v}' for k, v in values.items())


@pytest.mark.parametrize('changes', [dict(TimeLimit='02:00:00'), dict(NumNodes='2'), dict(NumCPUs='8'),
    dict(AllocTRES='gres/gpu=2,gres/gpu:v100=2'), dict(AllocTRES='gres/gpu=1,gres/gpu:a100=1'),
    dict(JobId='456'), dict(JobState='PENDING'), dict(AllocTRES='mem=64G,gres/gpu=1,gres/gpu:v100=1')])
def test_reject_unapproved_allocation(changes):
    with pytest.raises(ValueError):
        pilot.allocation_deadline(allocation(**changes), '123')


def test_deadline_uses_remaining_allocation():
    deadline = pilot.allocation_deadline(allocation(EndTime=dt.datetime.fromtimestamp(time.time() + 100).isoformat()), '123')
    assert 38 < deadline - time.monotonic() <= 40
    with pytest.raises(TimeoutError):
        pilot.allocation_deadline(allocation(EndTime=dt.datetime.fromtimestamp(time.time() + 30).isoformat()), '123')


@pytest.mark.parametrize('code,exception,status', [
    ('print("ok")', None, 'completed'),
    ('raise SystemExit(7)', RuntimeError, 'failed'),
    ('import time; time.sleep(10)', subprocess.TimeoutExpired, 'failed'),
])
def test_subprocess_failure_and_timing_survive(tmp_path, code, exception, status):
    def run():
        pilot.run_child([sys.executable, '-c', code], cwd=tmp_path, records=tmp_path,
                        name='case', deadline=time.monotonic() + 0.2)
    if exception:
        with pytest.raises(exception):
            run()
    else:
        run()
    result = json.loads((tmp_path / 'case.timing.json').read_text())
    assert result['status'] == status and 0 <= result['elapsed_seconds'] < 3
    assert len((tmp_path / 'events.jsonl').read_text().splitlines()) == 2


def test_interruption_kills_child_and_records_failure(tmp_path, monkeypatch):
    original = subprocess.Popen
    children = []

    def spawn(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)

        def interrupt(**_kwargs):
            raise InterruptedError('synthetic Slurm warning signal')

        monkeypatch.setattr(child, 'communicate', interrupt)
        return child

    monkeypatch.setattr(pilot.subprocess, 'Popen', spawn)
    with pytest.raises(InterruptedError):
        pilot.run_child([sys.executable, '-c', 'import time; time.sleep(10)'], cwd=tmp_path,
                        records=tmp_path, name='signal', deadline=time.monotonic() + 5)
    assert children[0].poll() is not None
    record = json.loads((tmp_path / 'signal.timing.json').read_text())
    assert record['status'] == 'failed' and 'InterruptedError' in record['error']


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    plan = {
        'version': 1,
        'proposed_remote_root': str(tmp_path),
        'source_files': {'walk_like_that/demo.py': '0' * 64},
        'checkpoint': 'checkpoint.pt',
        'checkpoint_sha256': 'ckpt-sha',
        'data': 'data/100style.pkl',
        'classifier': 'classifier.pt',
        'classifier_sha256': 'clf-sha',
        'data_manifest': 'experiments/reproduction/diffusion_all100_local.json',
        'schedule': 'experiments/reproduction/evaluation_schedule_v1.json',
        'classifier_acceptance': 'experiments/reproduction/classifier_frozen_v1.json',
        'output': 'runs/pilot_output',
        'invocations': pilot.SPECS,
        'allocation': dict(gpus=1, gpu_type='v100', cpus=4, memory='32G', walltime='01:00:00', max_gpu_hours=1),
    }
    (tmp_path / 'pilot_plan.json').write_text(json.dumps(plan))
    for name in ('verify_inputs.py', 'reproduction_pilot.py', 'reproduction_pilot.slurm'):
        (tmp_path / name).write_text('test fixture')
    names = ['pilot_plan.json', 'verify_inputs.py', 'reproduction_pilot.py', 'reproduction_pilot.slurm']
    (tmp_path / 'wrapper_manifest.json').write_text(json.dumps({n: pilot.digest(tmp_path / n) for n in names}))
    (tmp_path / 'snapshot').mkdir()
    monkeypatch.setattr(pilot, '__file__', str(tmp_path / 'reproduction_pilot.py'))
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    return tmp_path, plan


def fake_execution(monkeypatch, bundle, fail=None):
    root, plan = bundle
    calls = []
    preflight = dict(status='verified', model_and_classifier_state_loaded=True,
                     schedule_sha256='schedule', data_protocol_sha256='protocol',
                     selected_cases={kind: [dict(id=f'{kind}_{i}') for i in range(count)]
                                     for kind, count in [('transition', 5), ('single', 1)]})

    def child(argv, *, cwd, records, name, deadline, stdin=None):
        calls.append(name)
        if name == fail:
            raise TimeoutError('synthetic timeout')
        if name == 'allocation':
            (records / 'allocation.stdout').write_text(allocation())
        elif name == 'preflight':
            assert json.loads(stdin)['source_root'] == str(root / 'snapshot')
            (records / 'preflight.stdout').write_text(json.dumps(preflight))
        elif name in ('transition', 'single'):
            assert argv == pilot.generation_command(plan, next(s for s in pilot.SPECS if s['kind'] == name))
            for case in preflight['selected_cases'][name]:
                path = root / 'snapshot' / plan['output'] / name / (case['id'] + '.npz')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'synthetic rollout')
                path.with_suffix('.json').write_text(json.dumps(dict(case=case, rollout_sha256=pilot.digest(path),
                    checkpoint_sha256=plan['checkpoint_sha256'], classifier_sha256=plan['classifier_sha256'],
                    schedule_sha256='schedule', data_protocol_sha256='protocol')))
    monkeypatch.setattr(pilot, 'run_child', child)
    return calls


@pytest.mark.parametrize('fail,expected_count,expected_calls', [
    (None, 6, ['allocation', 'gpu', 'cuda', 'preflight', 'transition', 'single']),
    ('cuda', 0, ['allocation', 'gpu', 'cuda']),
    ('preflight', 0, ['allocation', 'gpu', 'cuda', 'preflight']),
    ('single', 5, ['allocation', 'gpu', 'cuda', 'preflight', 'transition', 'single']),
])
def test_order_preflight_gate_and_partial_outputs(bundle, monkeypatch, fail, expected_count, expected_calls):
    calls = fake_execution(monkeypatch, bundle, fail)
    root, plan = bundle
    assert pilot.execute(root) == (1 if fail else 0)
    result = json.loads((root / 'attempt/result.json').read_text())
    assert result['completed_cases'] == expected_count
    assert calls == expected_calls
    before = (root / 'attempt/result.json').read_bytes()
    with pytest.raises(FileExistsError):
        pilot.execute(root)
    assert (root / 'attempt/result.json').read_bytes() == before


def test_bundle_tamper_blocks_execution(bundle, monkeypatch):
    root, _ = bundle
    calls = fake_execution(monkeypatch, bundle)
    (root / 'verify_inputs.py').write_text('changed')
    assert pilot.execute(root) == 1
    assert not calls
    assert 'checksum mismatch' in (root / 'attempt/result.json').read_text()


def test_existing_outputs_preserved(bundle, monkeypatch):
    root, plan = bundle
    output = root / 'snapshot' / plan['output']
    output.mkdir(parents=True)
    (output / 'partial.npz').write_bytes(b'previous')
    calls = fake_execution(monkeypatch, bundle)
    assert pilot.execute(root) == 1
    assert not calls
    assert (output / 'partial.npz').read_bytes() == b'previous'
    assert not (root / 'attempt/artifacts.json').exists()


def test_corrupt_rollout_rejected(bundle, monkeypatch):
    fake_execution(monkeypatch, bundle)
    root, plan = bundle
    assert pilot.execute(root) == 0
    preflight = json.loads((root / 'attempt/preflight.stdout').read_text())
    output = root / 'snapshot' / plan['output']
    next(output.rglob('*.npz')).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='provenance mismatch'):
        pilot.inventory(output, preflight, plan)
