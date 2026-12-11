"""External scoring mechanics. Caller must pin/approve the plan and allocation.

No submission, retries, or subset scoring. Each stage is a fresh bounded process;
the final result is complete only after post-score input and coverage checks.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from reproduction_scoring_guard import digest, require, verify_sources
from reproduction_pilot import write_json


STAGES = ('prepare', 'single', 'transition', 'finish')


def load_verified(plan):
    """Must run in a fresh child, before importing any scientific module."""
    snapshot = Path(plan['snapshot']).resolve()
    require(bool(plan['source_files']), 'Missing frozen source manifest')
    verify_sources(snapshot, plan['source_files'])
    for key in ('schedule', 'data', 'classifier', 'classifier_acceptance', 'skeleton'):
        item = plan['inputs'][key]
        require(digest(item['path']) == item['sha256'], f'Input mismatch: {key}')
    require(plan['inputs']['classifier']['sha256'] == plan['provenance']['classifier_sha256'],
            'Classifier identity mismatch')
    require(not any(k == 'walk_like_that' or k.startswith('walk_like_that.') for k in sys.modules),
            'Scientific modules imported before source verification')
    sys.path.insert(0, str(snapshot))
    import walk_like_that
    require(Path(walk_like_that.__file__).resolve().is_relative_to(snapshot), 'Wrong scientific import root')
    import numpy as np
    with np.load(plan['inputs']['skeleton']['path'], allow_pickle=False) as z:
        skeleton = {k: z[k] for k in ('parents', 'joint_names', 'offsets')}
    schedule = json.loads(Path(plan['inputs']['schedule']['path']).read_text())
    shards = []
    for shard in plan['shards']:
        require(digest(shard['inventory']) == shard['inventory_sha256'], 'Generation inventory changed')
        shards.append((Path(shard['root']), json.loads(Path(shard['inventory']).read_text())))
    return schedule, skeleton, shards


def view_entries(index, attempt):
    return {attempt/'views'/row['kind']/(row['case_id']+suffix): (Path(row[key]), row[key+'_sha256'])
            for row in index['files'] for suffix, key in (('.npz', 'npz'), ('.json', 'report'))}


def create_views(index, attempt):
    (attempt/'views').mkdir()
    for kind in ('single', 'transition'):
        (attempt/'views'/kind).mkdir()
    for path, (target, _) in view_entries(index, attempt).items():
        path.symlink_to(target)


def verify_views(index, attempt):
    expected = view_entries(index, attempt)
    view = attempt/'views'
    require(view.is_dir() and not view.is_symlink(), 'Invalid view root')
    for kind in ('single', 'transition'):
        require((view/kind).is_dir() and not (view/kind).is_symlink(), 'Invalid view directory')
    require(set(view.iterdir()) == {view/'single', view/'transition'}, 'Unexpected view directory')
    actual = {p for kind in ('single', 'transition') for p in (view/kind).iterdir()}
    require(actual == set(expected), 'Scorer view coverage changed')
    for path, (target, sha) in expected.items():
        require(path.is_symlink() and path.resolve() == target and digest(path) == sha,
                f'Scorer view changed: {path.name}')


def check_scores(schedule, single, transition):
    """Coverage checks only: retain frozen metrics and their undefined values."""
    from walk_like_that.evaluation.reproduction_schedule import cases
    require(set(single['per_style']) == set(schedule['styles']), 'Single style coverage mismatch')
    metrics = ('fid', 'style_accuracy', 'position_error_cm', 'yaw_error_deg',
               'conditioned/position_error_cm', 'conditioned/yaw_error_deg',
               'command_trajectory/position_error_cm', 'command_trajectory/yaw_error_deg')
    import math
    for row in [single['mean'], *single['per_style'].values()]:
        require(all(isinstance(row[k], (int, float)) and math.isfinite(row[k]) for k in metrics),
                'Missing/nonfinite metric')
        require(row['foot_sliding_cm'] is None or math.isfinite(row['foot_sliding_cm']), 'Nonfinite sliding')
    for row in single['per_style'].values():
        require(row['trajectory_clips'] == dict(total=1, conditioned=1, command_trajectory=1),
                'Trajectory coverage mismatch')
        require(row['foot_contact']['clips'] == 1, 'Contact clip coverage mismatch')
    require(single['protocol']['sliding_styles_total'] == len(schedule['styles']), 'Sliding coverage mismatch')
    require(single['protocol']['sliding_styles_defined'] ==
            sum(r['foot_sliding_cm'] is not None for r in single['per_style'].values()), 'Sliding defined count mismatch')
    required = schedule['transition']['count']
    require(transition['complete'] is True and transition['cases_observed'] == required
            and transition['cases_required'] == required and transition['missing_cases'] == [],
            'Transition coverage mismatch')
    pairs = {}
    for case in cases(schedule, 'transition'):
        key = case['source_style']+'->'+case['style']
        pairs[key] = pairs.get(key, 0)+1
    require(set(transition['per_pair']) == set(pairs), 'Transition pair coverage mismatch')
    for key, count in pairs.items():
        row = transition['per_pair'][key]
        require(row['observed'] == row['required'] == count and
                isinstance(row['success_rate'], (int, float)) and 0 <= row['success_rate'] <= 1,
                'Incomplete transition pair')
    require(isinstance(transition['success_rate'], (int, float)) and 0 <= transition['success_rate'] <= 1,
            'Invalid transition success rate')


def worker(stage, plan, attempt):
    schedule, skeleton, shards = load_verified(plan)
    from reproduction_scoring_guard import validate_outputs
    if stage == 'prepare':
        index = validate_outputs(schedule, plan['provenance'], skeleton, shards)
        write_json(attempt/'index.json', index)
        create_views(index, attempt)
        verify_views(index, attempt)
        return
    index = json.loads((attempt/'index.json').read_text())
    verify_views(index, attempt)
    if stage == 'single':
        import torch
        torch.set_num_threads(4)
        from walk_like_that.evaluation.evaluate import evaluate
        inputs = plan['inputs']
        report = evaluate(inputs['data']['path'], attempt/'views/single', inputs['classifier']['path'],
                          True, inputs['classifier_acceptance']['path'])
        write_json(attempt/'single.json', report)
    elif stage == 'transition':
        from walk_like_that.evaluation.reproduction_generate import summarize_transitions
        write_json(attempt/'transition.json', summarize_transitions(
            attempt/'views/transition', plan['inputs']['schedule']['path']))
    elif stage == 'finish':
        current = validate_outputs(schedule, plan['provenance'], skeleton, shards)
        require(current == index, 'Inputs changed during scoring')
        check_scores(schedule, json.loads((attempt/'single.json').read_text()),
                     json.loads((attempt/'transition.json').read_text()))
        # Preserve each existing latency/accuracy, without defining new aggregates.
        with (attempt/'transition_cases.jsonl').open('x') as stream:
            for row in current['files']:
                if row['kind'] == 'transition':
                    report = json.loads(Path(row['report']).read_text())
                    stream.write(json.dumps(dict(case=report['case'], transition=report['transition'],
                                                 report_sha256=row['report_sha256']), allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        write_json(attempt/'verified.json', dict(complete=True, counts=current['counts'],
                   provenance=current['provenance'], artifacts={name: digest(attempt/name) for name in
                   ('single.json', 'transition.json', 'transition_cases.jsonl', 'index.json')}))
    else:
        raise ValueError('Unknown stage')


def run_stage(stage, attempt, deadline, env):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Scoring deadline reached')
    process = None
    started = time.monotonic()
    record = dict(stage=stage, status='failed')
    try:
        with (attempt/(stage+'.stdout')).open('xb') as out, (attempt/(stage+'.stderr')).open('xb') as err:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', stage,
                '--attempt', str(attempt)], cwd=attempt, env=env, stdout=out, stderr=err,
                stdin=subprocess.DEVNULL, start_new_session=True)
            code = process.wait(timeout=remaining)
        record['returncode'] = code
        require(code == 0, f'{stage} exited {code}; inspect retained stderr')
        record['status'] = 'completed'
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        record['elapsed_seconds'] = time.monotonic()-started
        write_json(attempt/(stage+'.timing.json'), record)


def execute(plan, attempt, seconds):
    """Caller supplies remaining allocation seconds minus shutdown reserve (<=8h).

    Caller must verify allocation, approved plan identities, skeleton derivation,
    immutable shard ownership and wrapper bundle before invoking this function.
    """
    require(0 < seconds <= 8*3600-60, 'Scoring budget exceeds approved bound')
    deadline = time.monotonic()+seconds
    attempt = Path(attempt).resolve()
    attempt.mkdir(exist_ok=False)
    result = dict(status='running', complete=False)
    write_json(attempt/'result.json', result)
    previous = {}
    try:
        def interrupted(signum, _frame):
            raise InterruptedError(f'Received signal {signum}')
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            previous[sig] = signal.signal(sig, interrupted)
        write_json(attempt/'plan.json', plan)
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   CUDA_VISIBLE_DEVICES='', PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1',
                   MPLCONFIGDIR=str(attempt/'mpl'))
        for stage in STAGES:
            run_stage(stage, attempt, deadline, env)
        verified = json.loads((attempt/'verified.json').read_text())
        require(verified['complete'] is True, 'Missing completion verification')
        result.update(status='completed', complete=True, verification_sha256=digest(attempt/'verified.json'))
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        write_json(attempt/'result.json', result)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=STAGES, required=True)
    parser.add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    worker(args.worker, json.loads((args.attempt/'plan.json').read_text()), args.attempt)
