"""External guard regression tests: no training or model inference."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from walk_like_that.data.reproduction_protocol import json_hash
from walk_like_that.evaluation.reproduction_schedule import cases, commands, transition_result

SPEC = importlib.util.spec_from_file_location('guard', Path(__file__).parents[1]/'scripts/slurm/reproduction_scoring_guard.py')
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def inventory(root):
    return {'files': {p.relative_to(root).as_posix(): {'bytes': p.stat().st_size, 'sha256': guard.digest(p)}
                      for p in root.rglob('*') if p.is_file()}}


@pytest.fixture
def bundle(tmp_path):
    schedule = json.loads(Path('experiments/reproduction/evaluation_schedule_v1.json').read_text())
    schedule['styles'] = schedule['styles'][:2]
    schedule['single'].update(count=2, seconds=1)
    schedule['transition']['count'] = 10
    provenance = dict(checkpoint_sha256='a'*64, classifier_sha256=schedule['classifier_sha256'],
                      schedule_sha256=json_hash(schedule), data_protocol_sha256='b'*64)
    skeleton = dict(parents=np.array([-1, 0]), joint_names=np.array(['root', 'foot']), offsets=np.zeros((2, 3)))
    root = tmp_path/'outputs'
    for kind in ('single', 'transition'):
        (root/kind).mkdir(parents=True)
        for case in cases(schedule, kind):
            n = round(case['seconds']*schedule['fps'])
            starts = np.array([0, 150]) if kind == 'transition' else np.array([0])
            arrays = dict(skeleton, features=np.zeros((n,33)), fps=np.array(30), style_name=np.array(case['style']),
                          condition_call_start=starts, condition_local=np.zeros((len(starts),20,4)),
                          condition_anchor=np.zeros((len(starts),3)))
            arrays.update({k: np.zeros((n,3)) for k in ('desired','conditioned','commands','command_trajectory')})
            arrays['user_commands'] = commands(schedule,case)
            report = dict(provenance, case=case)
            if kind == 'transition':
                target = schedule['styles'].index(case['style'])
                arrays['style_labels'] = np.r_[np.full(150,1-target), np.full(150,target)]
                report['predicted_post_switch_labels'] = [target]*18
                report['transition'] = transition_result([target]*18,target,150,30)
            path = root/kind/(case['id']+'.npz')
            np.savez(path, **arrays)
            report['rollout_sha256'] = guard.digest(path)
            path.with_suffix('.json').write_text(json.dumps(report))
    return schedule, provenance, skeleton, root


def run(bundle):
    schedule, provenance, skeleton, root = bundle
    return guard.validate_outputs(schedule, provenance, skeleton, [(root, inventory(root))])


def test_complete_and_frozen_coverage(bundle):
    result = run(bundle)
    assert result['complete'] and result['counts'] == {'single':2, 'transition':10}
    assert len(result['files']) == 12
    schedule = json.loads(Path('experiments/reproduction/evaluation_schedule_v1.json').read_text())
    assert len(list(cases(schedule,'single'))) == 100
    assert len(list(cases(schedule,'transition'))) == 49500


@pytest.mark.parametrize('mode', ['missing_pair','missing_npz','extra','duplicate','symlink','stale_inventory'])
def test_inventory_rejections(bundle, mode):
    schedule, provenance, skeleton, root = bundle
    inv = inventory(root)
    path = next((root/'single').glob('*.npz'))
    if mode == 'missing_pair':
        path.with_suffix('.json').unlink(); path.unlink()
    elif mode == 'missing_npz': path.unlink()
    elif mode == 'extra': (root/'extra.txt').write_text('unexpected')
    elif mode == 'symlink': (root/'link').symlink_to(path)
    elif mode == 'stale_inventory': path.write_bytes(b'corrupt')
    shards = [(root, inv if mode == 'stale_inventory' else inventory(root))]
    if mode == 'duplicate': shards *= 2
    with pytest.raises(ValueError):
        guard.validate_outputs(schedule, provenance, skeleton, shards)


@pytest.mark.parametrize('field', ['checkpoint_sha256','classifier_sha256','schedule_sha256','data_protocol_sha256','case','rollout_sha256','predicted_post_switch_labels','transition'])
def test_report_rejections(bundle, field):
    root = bundle[-1]
    path = next((root/'transition').glob('*.json'))
    report = json.loads(path.read_text())
    if field == 'case': report[field]['seed'] += 1
    elif field == 'predicted_post_switch_labels': report[field] = [100]*18
    elif field == 'transition': report[field]['first_success_seconds'] = 99
    else: report[field] = 'c'*64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError): run(bundle)


@pytest.mark.parametrize('field', ['features','desired','conditioned','command_trajectory','parents','offsets','joint_names','fps','style_name','user_commands','style_labels','condition_call_start','condition_local','condition_anchor'])
def test_payload_rejections(bundle, field):
    root = bundle[-1]
    path = next((root/'transition').glob('*.npz'))
    with np.load(path) as z: arrays = {k:z[k] for k in z.files}
    if field in ('features','desired','conditioned','command_trajectory'): arrays[field].flat[0] = np.nan
    elif field in ('parents','offsets','fps','user_commands','style_labels','condition_call_start'): arrays[field] = arrays[field]+1
    elif field in ('joint_names','style_name'): arrays[field] = np.full(arrays[field].shape,'wrong')
    else: arrays[field] = arrays[field][:-1]
    np.savez(path, **arrays)
    report_path = path.with_suffix('.json')
    report = json.loads(report_path.read_text()); report['rollout_sha256'] = guard.digest(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError): run(bundle)


def test_two_disjoint_shards(bundle, tmp_path):
    schedule, provenance, skeleton, root = bundle
    other = tmp_path/'other'; (other/'single').mkdir(parents=True)
    path = next((root/'single').glob('*.npz'))
    for p in (path,path.with_suffix('.json')): p.rename(other/'single'/p.name)
    result = guard.validate_outputs(schedule,provenance,skeleton,[(root,inventory(root)),(other,inventory(other))])
    assert len(result['files']) == 12


def test_source_and_approved_schedule_guard(bundle,tmp_path):
    path=tmp_path/'source.py';path.write_text('frozen')
    files={'source.py':guard.digest(path)}
    assert guard.verify_sources(tmp_path,files)==1
    path.write_text('changed')
    with pytest.raises(ValueError):guard.verify_sources(tmp_path,files)
    schedule,provenance,skeleton,root=bundle
    schedule=copy.deepcopy(schedule);schedule['single']['seed_base']+=1
    with pytest.raises(ValueError,match='Approved schedule'):
        guard.validate_outputs(schedule,provenance,skeleton,[(root,inventory(root))])
