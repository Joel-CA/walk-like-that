"""Bounded runtime verification/audit hooks; no submission or live site launcher.

Caller pins this bundle and plan and proves exclusive output ownership, stopped
predecessor writers and storage safety. These adapters do not establish those gates.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

from reproduction_pilot import digest, run_child, write_json
from reproduction_serial import allocations, require


def selected_cases(schedule, spec):
    from walk_like_that.evaluation.reproduction_schedule import cases
    require(spec in allocations() and spec['kind'] == 'generation', 'Unknown generation allocation')
    selected = {}
    for shard in spec['specs']:
        rows = list(itertools.islice(cases(schedule, shard['kind']), shard['start'],
                                    shard['start']+shard['count']))
        require(len(rows) == shard['count'], 'Shard exceeds schedule')
        selected.update({shard['kind']+'/'+row['id']: row for row in rows})
    require(len(selected) == sum(s['count'] for s in spec['specs']), 'Duplicate selected case')
    return selected


def load_inputs(plan):
    """Fresh-process source/hash gate before scientific imports or pickle loading."""
    from reproduction_scoring import load_verified
    scoring = dict(plan['scoring'], shards=[])
    require(Path(plan['snapshot']).resolve() == Path(scoring['snapshot']).resolve(), 'Snapshot mismatch')
    inputs = scoring['inputs']
    for key in ('checkpoint', 'data_manifest'):
        require(digest(inputs[key]['path']) == inputs[key]['sha256'], 'Input mismatch: '+key)
    for key in ('checkpoint', 'data', 'data_manifest', 'schedule', 'classifier', 'classifier_acceptance'):
        require(Path(plan['generation'][key]).is_absolute(), 'Absolute generation paths required')
        require(Path(plan['generation'][key]).resolve() == Path(inputs[key]['path']).resolve(),
                'Generation/scoring input mismatch: '+key)
    require(inputs['checkpoint']['sha256'] == scoring['provenance']['checkpoint_sha256'],
            'Checkpoint identity mismatch')
    schedule, skeleton, _ = load_verified(scoring)
    return schedule, skeleton


def semantic(plan, spec):
    schedule, skeleton = load_inputs(plan)
    import numpy as np
    import pickle
    import torch
    from walk_like_that.train_diffusion import load_checkpoint
    from walk_like_that.data.reproduction_protocol import apply_manifest, json_hash
    from walk_like_that.evaluation.classifier_validation import validate_acceptance
    from walk_like_that.evaluation.reproduction_schedule import make_schedule
    from walk_like_that.evaluation.source_roundtrip import canonical_name
    from walk_like_that.evaluation.style_accuracy import StyleClassifier

    torch.set_num_threads(4)
    inputs = plan['scoring']['inputs']
    path = lambda key: inputs[key]['path']
    protocol = json.loads(Path(path('data_manifest')).read_text())
    acceptance = json.loads(Path(path('classifier_acceptance')).read_text())
    with open(path('data'), 'rb') as stream:
        dataset = pickle.load(stream)
    model, _, saved = load_checkpoint(path('checkpoint'), 'cpu')
    require(saved['epoch'] == 99 and model.config.epochs == 100 and saved['step'] == 937700
            and saved['diagnostic_only'] is False, 'Wrong final checkpoint semantics')
    require(saved['data_protocol_sha256'] == json_hash(protocol) ==
            plan['scoring']['provenance']['data_protocol_sha256'], 'Data protocol mismatch')
    apply_manifest(dataset, model.config, protocol, path('data'))
    require(schedule == make_schedule(protocol, acceptance), 'Frozen schedule mismatch')
    require(json_hash(schedule) == plan['scoring']['provenance']['schedule_sha256'], 'Schedule identity mismatch')
    classifier = torch.load(path('classifier'), map_location='cpu', weights_only=False)
    validate_acceptance(classifier, path('classifier'), path('data'), dataset, acceptance)
    scoring = StyleClassifier(classifier['feature_dim'], len(classifier['styles'])).eval()
    scoring.load_state_dict(classifier['model'])
    common = schedule['references'][schedule['common_history']['style']][0]
    motion = next(m for m in dataset['motions'] if canonical_name(m['filename']) == common['filename'])
    expected = dict(parents=saved['parents'], joint_names=saved['joint_names'], offsets=motion['offsets'])
    for key in expected:
        require(np.array_equal(skeleton[key], expected[key]), 'Skeleton derivation mismatch: '+key)
    selected = selected_cases(schedule, spec) if spec['kind'] == 'generation' else {}
    gpu = None
    if spec['gpus']:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One CUDA device required')
        gpu = torch.cuda.get_device_name(0)
        require('V100' in gpu, 'Expected V100')
        # Force a CUDA allocation/operation, not just driver discovery.
        require(torch.ones(1, device='cuda').sum().item() == 1, 'CUDA operation failed')
    from reproduction_scoring_guard import verify_sources
    verify_sources(plan['snapshot'], plan['scoring']['source_files'])
    for key, item in inputs.items():
        require(digest(item['path']) == item['sha256'], 'Input changed during verification: '+key)
    return dict(complete=True, allocation=spec['key'], epoch=99, step=937700,
                model_and_classifier_state_loaded=True, gpu=gpu,
                selected_cases=selected, provenance=plan['scoring']['provenance'])


def audit_shard(schedule, provenance, skeleton, spec, output, records):
    """First durable generation inventory plus independent exact-payload audit."""
    from walk_like_that.data.reproduction_protocol import json_hash
    from reproduction_scoring_guard import PROVENANCE, validate_payload
    require(set(provenance) == set(PROVENANCE) and all(
        isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v)
        for v in provenance.values()), 'Invalid provenance')
    require(provenance['schedule_sha256'] == json_hash(schedule) and
            provenance['classifier_sha256'] == schedule['classifier_sha256'], 'Schedule provenance mismatch')
    selected = selected_cases(schedule, spec)
    require(output.is_dir() and not output.is_symlink(), 'Invalid output root')
    entries = list(output.rglob('*'))
    require(not any(p.is_symlink() for p in entries), 'Symlink in outputs')
    actual = {p.relative_to(output).as_posix() for p in entries if p.is_file()}
    expected = {stem+suffix for stem in selected for suffix in ('.json', '.npz')}
    require(actual == expected, 'Exact shard coverage mismatch')
    files = {name: dict(bytes=(output/name).stat().st_size, sha256=digest(output/name))
             for name in sorted(actual)}
    inventory = records/'inventory.json'
    # Never rebuild/replace an inventory following a failed attempt.
    from reproduction_serial import exclusive_json
    exclusive_json(inventory, dict(files=files))
    for stem, case in selected.items():
        report = json.loads((output/(stem+'.json')).read_text())
        require(report['case'] == case, 'Case mismatch: '+stem)
        require(all(report[k] == v for k, v in provenance.items()), 'Payload provenance mismatch')
        require(report['rollout_sha256'] == files[stem+'.npz']['sha256'], 'Rollout digest mismatch')
        validate_payload(output/(stem+'.npz'), case, schedule, skeleton, report)
    require({p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()} == actual,
            'Output coverage changed during audit')
    for name, row in files.items():
        require(not (output/name).is_symlink() and (output/name).stat().st_size == row['bytes']
                and digest(output/name) == row['sha256'], 'Output changed during audit')
    return dict(complete=True, counts={s['kind']: s['count'] for s in spec['specs']},
                inventory=str(inventory), inventory_sha256=digest(inventory))


def worker(stage, request, records):
    plan, spec = request['plan'], request['spec']
    require(spec in allocations(), 'Unknown allocation')
    if stage == 'verify':
        result = semantic(plan, spec)
    else:
        schedule, skeleton = load_inputs(plan)
        result = audit_shard(schedule, plan['scoring']['provenance'], skeleton, spec,
                             Path(request['output']), records)
    write_json(records/'verified.json', result)


class Adapters:
    """Create once per runtime attempt; each hook is exclusive and deadline-bound."""
    def __init__(self, records):
        self.records = Path(records).resolve()

    def _run(self, stage, plan, spec, deadline, output=None):
        records = self.records/stage
        records.mkdir(parents=True, exist_ok=False)
        write_json(records/'request.json', dict(plan=plan, spec=spec, output=str(output) if output else None))
        environment = {k: os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE',
            'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')}
        try:
            os.environ.update(PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                              OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            if not spec['gpus']:
                os.environ['CUDA_VISIBLE_DEVICES'] = ''
            run_child([sys.executable, str(Path(__file__).resolve()), '--worker', stage,
                       '--records', str(records)], cwd=records, records=records, name=stage, deadline=deadline)
            from reproduction_runtime import remaining
            remaining(deadline)
            result = json.loads((records/'verified.json').read_text())
            require(result['complete'] is True, 'Incomplete adapter result')
            return result
        finally:
            for key, value in environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def verify(self, plan, spec, deadline):
        return self._run('verify', plan, spec, deadline)

    def audit(self, plan, spec, output, deadline):
        return self._run('audit', plan, spec, deadline, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('verify', 'audit'), required=True)
    parser.add_argument('--records', type=Path, required=True)
    args = parser.parse_args()
    worker(args.worker, json.loads((args.records/'request.json').read_text()), args.records)
