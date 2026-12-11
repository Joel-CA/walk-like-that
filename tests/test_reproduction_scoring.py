"""Scoring orchestration and post-score regressions, without training."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from test_reproduction_scoring_guard import bundle, guard, inventory
from walk_like_that.evaluation.reproduction_generate import summarize_transitions

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts/slurm'
sys.path.insert(0, str(SCRIPTS))
import reproduction_scoring as scoring


def scores(schedule):
    row = {k: 0.0 for k in ('fid', 'style_accuracy', 'position_error_cm', 'yaw_error_deg',
        'conditioned/position_error_cm', 'conditioned/yaw_error_deg',
        'command_trajectory/position_error_cm', 'command_trajectory/yaw_error_deg')}
    row.update(foot_sliding_cm=None, foot_contact={'clips':1},
               trajectory_clips=dict(total=1, conditioned=1, command_trajectory=1))
    return dict(per_style={s:copy.deepcopy(row) for s in schedule['styles']}, mean=copy.deepcopy(row),
                protocol=dict(sliding_styles_total=len(schedule['styles']), sliding_styles_defined=0))


def prepared(bundle, tmp_path):
    schedule, provenance, skeleton, root = bundle
    index = guard.validate_outputs(schedule, provenance, skeleton, [(root, inventory(root))])
    attempt = tmp_path/'attempt'; attempt.mkdir()
    scoring.create_views(index, attempt)
    schedule_path = tmp_path/'schedule.json'; schedule_path.write_text(json.dumps(schedule))
    transition = summarize_transitions(attempt/'views/transition', schedule_path)
    return index, attempt, transition


def test_real_transition_scorer_and_views(bundle, tmp_path):
    index, attempt, transition = prepared(bundle, tmp_path)
    scoring.verify_views(index, attempt)
    scoring.check_scores(bundle[0], scores(bundle[0]), transition)
    with pytest.raises(FileExistsError): scoring.create_views(index, attempt)


@pytest.mark.parametrize('damage', ['extra', 'missing', 'redirect', 'bytes', 'directory'])
def test_views_fail_closed(bundle, tmp_path, damage):
    index, attempt, _ = prepared(bundle, tmp_path)
    path = next((attempt/'views/single').iterdir())
    if damage == 'extra': (attempt/'views/single/extra').write_text('x')
    elif damage == 'missing': path.unlink()
    elif damage == 'redirect':
        path.unlink(); path.symlink_to(tmp_path/'absent')
    elif damage == 'bytes': path.write_bytes(b'changed')
    else: (attempt/'views/unexpected').mkdir()
    with pytest.raises(ValueError): scoring.verify_views(index, attempt)


@pytest.mark.parametrize('damage', ['style', 'trajectory', 'contact', 'metric', 'sliding', 'pair', 'count', 'missing'])
def test_post_score_coverage_rejections(bundle, tmp_path, damage):
    _, _, transition = prepared(bundle, tmp_path)
    single = scores(bundle[0]); row = next(iter(single['per_style'].values()))
    if damage == 'style': single['per_style'].pop(next(iter(single['per_style'])))
    elif damage == 'trajectory': row['trajectory_clips']['conditioned'] = 0
    elif damage == 'contact': row['foot_contact']['clips'] = 2
    elif damage == 'metric': row['fid'] = float('nan')
    elif damage == 'sliding': single['protocol']['sliding_styles_defined'] = 1
    elif damage == 'pair': transition['per_pair'].pop(next(iter(transition['per_pair'])))
    elif damage == 'count': transition['cases_observed'] -= 1
    else: transition['missing_cases'] = ['missing']
    with pytest.raises(ValueError): scoring.check_scores(bundle[0], single, transition)


@pytest.mark.parametrize('failed_stage', [None, *scoring.STAGES])
def test_order_exclusive_attempt_and_failure(tmp_path, monkeypatch, failed_stage):
    seen = []
    def run(stage, attempt, deadline, env):
        seen.append(stage)
        assert 0 < deadline-time.monotonic() <= 5
        assert env['CUDA_VISIBLE_DEVICES'] == '' and env['OMP_NUM_THREADS'] == '4'
        if stage == failed_stage: raise TimeoutError('bounded')
        if stage == 'finish': (attempt/'verified.json').write_text('{"complete": true}')
    monkeypatch.setattr(scoring, 'run_stage', run)
    attempt = tmp_path/'attempt'
    result = scoring.execute({}, attempt, 5)
    assert result['complete'] == (failed_stage is None)
    assert seen == list(scoring.STAGES[:scoring.STAGES.index(failed_stage)+1] if failed_stage else scoring.STAGES)
    assert json.loads((attempt/'result.json').read_text()) == result
    with pytest.raises(FileExistsError): scoring.execute({}, attempt, 5)


@pytest.mark.parametrize('seconds', [0, -1, 28800, float('nan')])
def test_budget_limit(tmp_path, seconds):
    with pytest.raises(ValueError): scoring.execute({}, tmp_path/'attempt', seconds)
    assert not (tmp_path/'attempt').exists()


def test_timeout_kills_child_and_records_failure(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    children = []
    def slow_child(argv, **kwargs):
        child = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(scoring.subprocess, 'Popen', slow_child)
    with pytest.raises(subprocess.TimeoutExpired):
        scoring.run_stage('prepare', tmp_path, time.monotonic()+.1, dict(os.environ))
    assert children[0].poll() is not None
    assert json.loads((tmp_path/'prepare.timing.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('damage', [None, 'payload', 'view', 'coverage'])
def test_fresh_workers_prepare_transition_finish(bundle, tmp_path, damage):
    schedule, provenance, skeleton, root = bundle
    snapshot = Path(__file__).resolve().parents[1]
    source_files = {'pyproject.toml': guard.digest(snapshot / 'pyproject.toml')}
    schedule_path = tmp_path/'schedule.json'; schedule_path.write_text(json.dumps(schedule))
    skeleton_path = tmp_path/'skeleton.npz'; np.savez(skeleton_path, **skeleton)
    inv = tmp_path/'inventory.json'; inv.write_text(json.dumps(inventory(root)))
    # Only prepare/transition/finish: these do not deserialize data/classifier.
    dummy = tmp_path/'dummy'; dummy.write_bytes(b'fixture')
    paths = dict(schedule=schedule_path, skeleton=skeleton_path, data=dummy,
                 classifier=dummy, classifier_acceptance=dummy)
    provenance = dict(provenance, classifier_sha256=guard.digest(dummy))
    schedule['classifier_sha256'] = provenance['classifier_sha256']
    from walk_like_that.data.reproduction_protocol import json_hash
    provenance['schedule_sha256'] = json_hash(schedule)
    schedule_path.write_text(json.dumps(schedule))
    for path in root.rglob('*.json'):
        report = json.loads(path.read_text()); report.update(provenance); path.write_text(json.dumps(report))
    inv.write_text(json.dumps(inventory(root)))
    plan = dict(snapshot=str(snapshot), source_files=source_files, provenance=provenance,
                inputs={k:dict(path=str(p), sha256=guard.digest(p)) for k,p in paths.items()},
                shards=[dict(root=str(root), inventory=str(inv), inventory_sha256=guard.digest(inv))])
    attempt = tmp_path/'attempt'; attempt.mkdir()
    (attempt/'plan.json').write_text(json.dumps(plan))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    for stage in ('prepare', 'transition'):
        scoring.run_stage(stage, attempt, time.monotonic()+30, env)
    (attempt/'single.json').write_text(json.dumps(scores(schedule)))
    if damage == 'payload': next((root/'single').glob('*.npz')).write_bytes(b'changed')
    elif damage == 'view': next((attempt/'views/single').iterdir()).unlink()
    elif damage == 'coverage': (attempt/'single.json').write_text(json.dumps(scores(dict(schedule, styles=[]))))
    if damage:
        with pytest.raises(ValueError, match='finish exited'):
            scoring.run_stage('finish', attempt, time.monotonic()+30, env)
        assert not (attempt/'verified.json').exists()
        return
    scoring.run_stage('finish', attempt, time.monotonic()+30, env)
    verified = json.loads((attempt/'verified.json').read_text())
    assert verified['counts'] == {'single':2, 'transition':10}
    assert len((attempt/'transition_cases.jsonl').read_text().splitlines()) == 10
    assert all(guard.digest(attempt/k) == v for k,v in verified['artifacts'].items())


def test_sources_rejected_before_scientific_import(tmp_path):
    source = tmp_path/'module.py'; source.write_text('original')
    plan = dict(snapshot=str(tmp_path), source_files={'module.py':guard.digest(source)})
    source.write_text('changed')
    with pytest.raises(ValueError, match='Frozen source mismatch'):
        scoring.load_verified(plan)
