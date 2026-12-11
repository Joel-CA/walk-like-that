"""Adapter isolation, semantic gates and exact selected payload coverage."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from test_reproduction_scoring_guard import bundle, guard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/slurm'))
import reproduction_adapters as adapter
from reproduction_serial import allocations
from walk_like_that.data.reproduction_protocol import json_hash


def test_all_fixed_shards_disjoint():
    schedule = json.loads(Path('experiments/reproduction/evaluation_schedule_v1.json').read_text())
    seen = set()
    for spec in allocations()[:-1]:
        selected = adapter.selected_cases(schedule, spec)
        assert len(selected) == 4960 and not seen.intersection(selected)
        seen.update(selected)
    assert len(seen) == 49600
    with pytest.raises(ValueError): adapter.selected_cases(schedule, allocations()[-1])


@pytest.mark.parametrize('damage', [None, 'missing', 'extra', 'case', 'provenance', 'payload', 'symlink', 'mutated'])
def test_exact_shard_audit(bundle, tmp_path, monkeypatch, damage):
    schedule, provenance, skeleton, root = bundle
    spec = dict(key='fixture', kind='generation', specs=[dict(kind='single',start=0,count=1),
                                                       dict(kind='transition',start=0,count=5)])
    monkeypatch.setattr(adapter, 'allocations', lambda: [spec])
    selected = adapter.selected_cases(schedule, spec)
    for path in root.rglob('*'):
        if path.is_file() and path.relative_to(root).with_suffix('').as_posix() not in selected:
            path.unlink()
    path = next((root/'single').glob('*.json'))
    if damage == 'missing': path.unlink()
    elif damage == 'extra': (root/'extra').write_text('x')
    elif damage in ('case','provenance','payload'):
        report = json.loads(path.read_text())
        if damage == 'case': report['case']['seed'] += 1
        elif damage == 'provenance': report['checkpoint_sha256'] = 'c'*64
        else: path.with_suffix('.npz').write_bytes(b'corrupt')
        path.write_text(json.dumps(report))
    elif damage == 'symlink': (root/'link').symlink_to(path)
    elif damage == 'mutated':
        import reproduction_scoring_guard
        original = reproduction_scoring_guard.validate_payload
        def mutate(*args):
            original(*args)
            path.write_text(path.read_text()+' ')
        monkeypatch.setattr(reproduction_scoring_guard, 'validate_payload', mutate)
    records = tmp_path/'audit'; records.mkdir()
    if damage:
        with pytest.raises(ValueError): adapter.audit_shard(schedule, provenance, skeleton, spec, root, records)
    else:
        result = adapter.audit_shard(schedule, provenance, skeleton, spec, root, records)
        assert result['counts'] == {'single':1,'transition':5}
        assert result['inventory_sha256'] == guard.digest(result['inventory'])
        with pytest.raises(FileExistsError):
            adapter.audit_shard(schedule, provenance, skeleton, spec, root, records)


@pytest.mark.parametrize('stage', ['verify', 'audit'])
def test_real_deadline_cleanup(tmp_path, monkeypatch, stage):
    import reproduction_pilot
    original = subprocess.Popen
    children = []
    def slow(*args, **kwargs):
        child = original([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(reproduction_pilot.subprocess, 'Popen', slow)
    hooks = adapter.Adapters(tmp_path/'hooks')
    before = dict(os.environ)
    with pytest.raises(subprocess.TimeoutExpired):
        hooks._run(stage, {}, allocations()[-1], time.monotonic()+.15)
    assert children[0].poll() is not None and dict(os.environ) == before
    assert json.loads((tmp_path/'hooks'/stage/(stage+'.timing.json')).read_text())['status'] == 'failed'
    with pytest.raises(FileExistsError): hooks._run(stage, {}, allocations()[-1], time.monotonic()+1)


def test_fresh_worker_rejects_input_before_science(tmp_path):
    item = tmp_path/'untrusted.pkl'; item.write_bytes(b'not a pickle')
    plan = dict(snapshot=str(tmp_path), scoring=dict(snapshot=str(tmp_path),
        inputs={'checkpoint':dict(path=str(item), sha256='0'*64)}))
    hooks = adapter.Adapters(tmp_path/'hooks')
    with pytest.raises(RuntimeError): hooks.verify(plan, allocations()[-1], time.monotonic()+15)
    stderr = (tmp_path/'hooks/verify/verify.stderr').read_text()
    assert 'Input mismatch: checkpoint' in stderr and 'pickle' not in stderr
    assert not (tmp_path/'hooks/verify/verified.json').exists()


@pytest.mark.parametrize('damage', [None, 'epoch', 'steps', 'diagnostic', 'protocol', 'schedule',
                                    'skeleton', 'classifier', 'cuda', 'changed_input'])
def test_semantic_gates(bundle, tmp_path, monkeypatch, damage):
    import torch
    import walk_like_that.train_diffusion as training
    import walk_like_that.data.reproduction_protocol as protocol_module
    import walk_like_that.evaluation.classifier_validation as validation
    import walk_like_that.evaluation.reproduction_schedule as schedules
    import walk_like_that.evaluation.style_accuracy as accuracy
    import reproduction_scoring_guard
    schedule, provenance, skeleton, _ = bundle
    protocol = {'fixture': True}
    provenance['data_protocol_sha256'] = json_hash(protocol)
    inputs = {}
    for key in ('checkpoint', 'data', 'data_manifest', 'classifier', 'classifier_acceptance'):
        path = tmp_path/(key+'.input')
        path.write_text(json.dumps(protocol if key == 'data_manifest' else {}))
        inputs[key] = dict(path=str(path), sha256=guard.digest(path))
    import pickle
    common = schedule['references'][schedule['common_history']['style']][0]
    Path(inputs['data']['path']).write_bytes(pickle.dumps({'motions':[
        dict(filename=common['filename'], offsets=skeleton['offsets'])]}))
    inputs['data']['sha256'] = guard.digest(inputs['data']['path'])
    plan = dict(snapshot=str(tmp_path), scoring=dict(inputs=inputs, provenance=provenance, source_files={}))
    saved = dict(epoch=99, step=937700, diagnostic_only=False,
                 data_protocol_sha256=json_hash(protocol), parents=skeleton['parents'], joint_names=skeleton['joint_names'])
    if damage == 'epoch': saved['epoch'] = 98
    elif damage == 'steps': saved['step'] -= 1
    elif damage == 'diagnostic': saved['diagnostic_only'] = True
    elif damage == 'protocol': saved['data_protocol_sha256'] = 'x'
    elif damage == 'skeleton': saved['parents'] = [0, 0]
    monkeypatch.setattr(adapter, 'load_inputs', lambda _: (schedule, skeleton))
    monkeypatch.setattr(training, 'load_checkpoint', lambda *a: (SimpleNamespace(config=SimpleNamespace(epochs=100)), None, saved))
    monkeypatch.setattr(protocol_module, 'apply_manifest', lambda *a: None)
    monkeypatch.setattr(schedules, 'make_schedule', lambda *a: {} if damage == 'schedule' else schedule)
    def acceptance(*args):
        if damage == 'classifier': raise ValueError('Classifier acceptance failed')
    monkeypatch.setattr(validation, 'validate_acceptance', acceptance)
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: dict(feature_dim=1, styles=['x'], model={}))
    monkeypatch.setattr(accuracy, 'StyleClassifier', lambda *a: SimpleNamespace(eval=lambda: SimpleNamespace(load_state_dict=lambda _: None)))
    monkeypatch.setattr(reproduction_scoring_guard, 'verify_sources', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    if damage == 'changed_input': Path(inputs['checkpoint']['path']).write_text('changed')
    spec = allocations()[0] if damage == 'cuda' else allocations()[-1]
    if damage:
        with pytest.raises(ValueError): adapter.semantic(plan, spec)
    else:
        result = adapter.semantic(plan, spec)
        assert result['complete'] and result['gpu'] is None and result['selected_cases'] == {}


@pytest.mark.parametrize('damage', [None, 'snapshot', 'relative', 'path', 'checkpoint_hash', 'manifest_hash', 'provenance'])
def test_generation_and_scoring_identity_binding(tmp_path, monkeypatch, damage):
    import reproduction_scoring
    inputs = {}
    for key in ('checkpoint','data','data_manifest','schedule','classifier','classifier_acceptance'):
        path = tmp_path/key; path.write_text(key)
        inputs[key] = dict(path=str(path), sha256=guard.digest(path))
    plan = dict(snapshot=str(tmp_path), generation={k:v['path'] for k,v in inputs.items()},
                scoring=dict(snapshot=str(tmp_path), inputs=inputs, shards=['future'],
                             provenance=dict(checkpoint_sha256=inputs['checkpoint']['sha256'])))
    def verified(scoring):
        assert scoring['shards'] == []
        return 'schedule', 'skeleton', []
    monkeypatch.setattr(reproduction_scoring, 'load_verified', verified)
    if damage == 'snapshot': plan['snapshot'] += '/other'
    elif damage == 'relative': plan['generation']['data'] = 'data'
    elif damage == 'path': plan['generation']['data'] += '-other'
    elif damage == 'checkpoint_hash': inputs['checkpoint']['sha256'] = '0'*64
    elif damage == 'manifest_hash': inputs['data_manifest']['sha256'] = '0'*64
    elif damage == 'provenance': plan['scoring']['provenance']['checkpoint_sha256'] = '0'*64
    if damage:
        with pytest.raises(ValueError): adapter.load_inputs(plan)
    else:
        assert adapter.load_inputs(plan) == ('schedule', 'skeleton')
        assert plan['scoring']['shards'] == ['future']


def test_adapter_success_deadline_and_environment(tmp_path, monkeypatch):
    before = dict(os.environ)
    seen = []
    def run(argv, **kw):
        seen.append(kw['deadline'])
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        assert os.environ['PYTHONPATH'] == ''
        adapter.write_json(kw['records']/'verified.json', dict(complete=True))
    monkeypatch.setattr(adapter, 'run_child', run)
    deadline = time.monotonic()+10
    assert adapter.Adapters(tmp_path).verify({}, allocations()[-1], deadline)['complete']
    assert seen == [deadline] and dict(os.environ) == before
