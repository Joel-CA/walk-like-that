"""Read-only guards for frozen evaluation outputs; no scoring or submission.

The caller must supply the approved schedule/provenance and skeleton from verified
inputs, and durable generation inventories (not inventories rebuilt from outputs).
Run again after scoring before declaring completeness. Inputs must remain immutable
throughout scoring; this check is not a filesystem lock or a scientific metric.
"""
import hashlib
import json
from pathlib import Path

import numpy as np



PROVENANCE = ('checkpoint_sha256', 'classifier_sha256', 'schedule_sha256', 'data_protocol_sha256')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_sources(snapshot, source_files):
    """Call before loading frozen scientific modules in the scoring process."""
    for name, expected in source_files.items():
        require(digest(Path(snapshot) / name) == expected, f'Frozen source mismatch: {name}')
    return len(source_files)


def coverage_index(schedule, shards):
    """Return an exact flat index over (output_root, recorded_inventory) pairs.

    Each root contains only single/ and transition/ output pairs. Inventory uses
    {"files": {"single/single_000.npz": {"bytes": ..., "sha256": ...}, ...}}.
    Empty, extra, missing, duplicate and symlinked files fail closed.
    """
    from walk_like_that.evaluation.reproduction_schedule import cases

    expected = {f'{kind}/{case["id"]}': case for kind in ('single', 'transition')
                for case in cases(schedule, kind)}
    for kind in ('single', 'transition'):
        require(sum(key.startswith(kind + '/') for key in expected) == schedule[kind]['count'],
                f'Schedule count mismatch: {kind}')
    index = {}
    for root, inventory in shards:
        root = Path(root)
        require(root.is_dir() and not root.is_symlink(), f'Invalid output root: {root}')
        entries = list(root.rglob('*'))
        require(not any(p.is_symlink() for p in entries), 'Symlink in output inventory')
        actual = {p.relative_to(root).as_posix() for p in entries if p.is_file()}
        require(actual == set(inventory['files']), 'Recorded inventory differs from files')
        require(bool(actual), 'Empty shard')
        for name in sorted(actual):
            path = Path(name)
            stem = path.with_suffix('').as_posix()
            require(path.suffix in ('.json', '.npz') and stem in expected,
                    f'Unexpected output: {name}')
            require(stem + '.json' in actual and stem + '.npz' in actual,
                    f'Missing output partner: {stem}')
            if path.suffix == '.json':
                require(stem not in index, f'Duplicate case: {stem}')
                index[stem] = (root, inventory['files'], expected[stem])
    require(set(index) == set(expected),
            f'Incomplete coverage: observed {len(index)}, required {len(expected)}')
    return index


def validate_payload(path, case, schedule, skeleton, report):
    """Inspect one payload at a time; compare topology to verified training inputs."""
    from walk_like_that.evaluation.reproduction_schedule import commands, transition_result

    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), 'Duplicate NPZ members')
        a = {key: z[key] for key in z.files}
    for key, value in a.items():
        require(value.dtype.kind != 'O', f'Object array: {key}')
        if value.dtype.kind in 'fciu':
            require(np.isfinite(value).all(), f'Nonfinite array: {key}')
    n = round(case['seconds'] * schedule['fps'])
    j = len(skeleton['parents'])
    for key in ('parents', 'joint_names', 'offsets'):
        require(np.array_equal(a[key], skeleton[key]), f'Skeleton mismatch: {key}')
    require(a['parents'].shape == (j,) and a['parents'].dtype.kind in 'iu', 'Invalid parents')
    require(a['joint_names'].shape == (j,) and a['offsets'].shape == (j, 3), 'Skeleton shape')
    require(a['fps'].shape == () and a['fps'].item() == schedule['fps'], 'FPS mismatch')
    require(a['style_name'].shape == () and a['style_name'].item() == case['style'], 'Style mismatch')
    require(a['features'].shape == (n, 15*j+3) and a['features'].dtype.kind == 'f', 'Feature shape/type')
    for key in ('desired', 'conditioned', 'command_trajectory', 'commands', 'user_commands'):
        require(a[key].shape == (n, 3) and a[key].dtype.kind == 'f', f'Trace shape/type: {key}')
    require(np.array_equal(a['user_commands'], commands(schedule, case)), 'Command schedule mismatch')
    starts = a['condition_call_start']
    require(starts.ndim == 1 and starts.dtype.kind in 'iu' and len(starts) > 0, 'Call start type')
    require(starts[0] == 0 and np.all(np.diff(starts) > 0) and starts[-1] < n, 'Call bounds')
    require(a['condition_local'].shape == (len(starts), 20, 4) and a['condition_local'].dtype.kind == 'f', 'Local condition shape/type')
    require(a['condition_anchor'].shape == (len(starts), 3) and a['condition_anchor'].dtype.kind == 'f', 'Anchor shape/type')
    if 'switch_frame' in case:
        switch = case['switch_frame']
        require(switch in starts, 'Missing switch call')
        expected = np.r_[np.full(switch, schedule['styles'].index(case['source_style'])),
                         np.full(n-switch, schedule['styles'].index(case['style']))]
        require(a['style_labels'].dtype.kind in 'iu' and np.array_equal(a['style_labels'], expected),
                'Style switch labels mismatch')
        labels = np.asarray(report['predicted_post_switch_labels'])
        require(labels.shape == ((n-switch)//8,) and labels.dtype.kind in 'iu', 'Classifier label shape/type')
        require(np.all((labels >= 0) & (labels < len(schedule['styles']))), 'Classifier label range')
        measured = transition_result(labels, schedule['styles'].index(case['style']), switch, schedule['fps'])
        require(report['transition'] == measured, 'Transition summary mismatch')


def validate_outputs(schedule, provenance, skeleton, shards):
    """No subset mode: return complete only after every scheduled pair passes.

    Returned file index can feed an exclusive scorer view; creating that view and
    checking scorer coverage are the orchestration caller's responsibility.
    """
    from walk_like_that.data.reproduction_protocol import json_hash

    require(set(provenance) == set(PROVENANCE), 'All approved provenance fields required')
    require(all(isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v)
                for v in provenance.values()), 'Invalid provenance digest')
    require(provenance['schedule_sha256'] == json_hash(schedule), 'Approved schedule mismatch')
    require(provenance['classifier_sha256'] == schedule['classifier_sha256'], 'Approved classifier mismatch')
    index = coverage_index(schedule, shards)
    verified = []
    for stem, (root, inventory, case) in sorted(index.items()):
        for suffix in ('.json', '.npz'):
            name = stem + suffix
            require((root/name).stat().st_size == inventory[name]['bytes'], f'Size mismatch: {name}')
            require(digest(root/name) == inventory[name]['sha256'], f'Checksum mismatch: {name}')
        report = json.loads((root/(stem+'.json')).read_text())
        require(report['case'] == case, f'Case mismatch: {stem}')
        for key, value in provenance.items():
            require(report[key] == value, f'Provenance mismatch: {stem}: {key}')
        require(report['rollout_sha256'] == inventory[stem+'.npz']['sha256'], 'Rollout digest mismatch')
        validate_payload(root/(stem+'.npz'), case, schedule, skeleton, report)
        verified.append(dict(case_id=case['id'], kind=stem.split('/')[0],
                             npz=str((root/(stem+'.npz')).resolve()),
                             report=str((root/(stem+'.json')).resolve()),
                             npz_sha256=inventory[stem+'.npz']['sha256'],
                             report_sha256=inventory[stem+'.json']['sha256']))
    return dict(complete=True, counts={kind: schedule[kind]['count'] for kind in ('single', 'transition')},
                provenance=provenance.copy(), files=verified)
