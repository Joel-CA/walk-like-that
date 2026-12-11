"""Frozen clip/style partitions for the documented reproduction adaptation."""
import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np

from ..config import Config
from ..evaluation.benchmark import digest
from ..evaluation.classifier_validation import validate_manifest as validate_classifier_manifest
from ..evaluation.source_roundtrip import canonical_name


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def content_identity(data):
    """Hash numerical clips and preprocessing metadata independently of path prefixes.

    Historical train/test assignments are intentionally excluded: this protocol
    replaces them. No motion arrays, source ranges, topology or offsets are omitted.
    """
    clips = []
    for motion in sorted(data['motions'], key=lambda m: canonical_name(m['filename'])):
        fields = {}
        for key, value in sorted(motion.items()):
            if key == 'filename':
                fields[key] = canonical_name(value)
            elif isinstance(value, np.ndarray):
                a = np.ascontiguousarray(value)
                fields[key] = dict(shape=list(a.shape), dtype=a.dtype.str,
                                   sha256=hashlib.sha256(a.tobytes()).hexdigest())
            else:
                fields[key] = value
        clips.append(fields)
    metadata = {k: data[k] for k in ('version', 'fps', 'joint_names', 'parent_indices', 'styles')}
    return dict(content_sha256=json_hash(dict(metadata=metadata, clips=clips)),
                skeleton_sha256=json_hash(dict(joint_names=data['joint_names'], parents=data['parent_indices'],
                    offsets=[dict(filename=c['filename'], offsets=c['offsets']) for c in clips])))


def unseen_styles(styles):
    # Prior development cases stay in training; rank is independent of measured scores.
    eligible = [s for s in styles if s not in ('Aeroplane', 'Dinosaur')]
    if len(styles) != 100:
        raise ValueError('The reproduction protocol requires exactly 100 styles')
    return sorted(sorted(eligible, key=lambda s: hashlib.sha256(
        ('wlt-unseen-v1:20261023:'+s).encode()).hexdigest())[:10])


def make_manifest(data, classifier_manifest, config, data_sha256, protocol):
    validate_classifier_manifest(data, classifier_manifest)
    if protocol not in ('all100', 'unseen90_10'):
        raise ValueError('Unknown diffusion protocol')
    holdout = unseen_styles(data['styles']) if protocol == 'unseen90_10' else []
    lookup = {canonical_name(m['filename']):m for m in data['motions']}
    partitions = {}
    for dest, source in [('train', 'train'), ('development', 'validation'), ('test', 'test')]:
        rows = []
        for row in classifier_manifest['splits'][source]:
            if dest != 'test' and row['style'] in holdout:
                continue
            m = lookup[row['filename']]
            n = len(m['global_root_positions'])
            if n < max(config.past_frames+config.future_frames, config.style_max):
                raise ValueError(f'Clip too short for frozen protocol: {row["filename"]}')
            windows = len(range(0, n-config.past_frames-config.future_frames+1, 5))
            rows.append(dict(filename=row['filename'], style=row['style'], frames=n, windows=windows))
        partitions[dest] = sorted(rows, key=lambda r:r['filename'])
    references = sorted([dict(filename=r['filename'], style=r['style'], frames=r['stop'])
                         for r in classifier_manifest['splits']['train']], key=lambda r:r['filename'])
    samples = sum(r['windows'] for r in partitions['train'])
    updates = math.ceil(samples/config.batch_size)
    return dict(version=1, protocol=protocol, data_sha256=data_sha256, identity=content_identity(data),
        classifier_partition_sha256=json_hash(classifier_manifest['splits']),
        config=config.to_dict(), styles=data['styles'], holdout_styles=holdout,
        holdout_rule='sha256(wlt-unseen-v1:20261023:STYLE), lowest 10 excluding Aeroplane/Dinosaur',
        splits=partitions, inference_reference_pool=references,
        sampling=dict(stride=5, replacement=False, shuffle=True, drop_last=False,
            reference='same clip; uniform integer length [style_min,style_max]; uniform start, prefer disjoint',
            training_windows=samples, updates_per_epoch=updates, total_updates=updates*config.epochs,
            clip_probabilities={r['filename']:r['windows']/samples for r in partitions['train']}),
        checkpoint_selection='fixed final epoch; development diagnostics only; no final-test selection')


def validate_manifest(data, config, manifest):
    if manifest['version'] != 1 or manifest['config'] != config.to_dict():
        raise ValueError('Diffusion protocol configuration mismatch')
    if manifest['styles'] != data['styles'] or manifest['identity'] != content_identity(data):
        raise ValueError('Diffusion protocol dataset content mismatch')
    expected_holdout = unseen_styles(data['styles']) if manifest['protocol'] == 'unseen90_10' else []
    if manifest['protocol'] not in ('all100','unseen90_10') or manifest['holdout_styles'] != expected_holdout:
        raise ValueError('Diffusion holdout protocol mismatch')
    lookup = {canonical_name(m['filename']):m for m in data['motions']}
    if len(lookup) != len(data['motions']):
        raise ValueError('Duplicate canonical clips')
    used = set()
    if set(manifest['splits']) != {'train','development','test'}:
        raise ValueError('Diffusion partitions missing')
    for split, rows in manifest['splits'].items():
        for row in rows:
            name = row['filename']; m = lookup[name]
            if name in used:
                raise ValueError('Diffusion clip leakage')
            used.add(name)
            n = len(m['global_root_positions'])
            if row['frames'] != n or row['style'] != m['style_name'] or row['windows'] != len(range(0,n-config.past_frames-config.future_frames+1,5)):
                raise ValueError('Diffusion clip metadata mismatch')
            if split != 'test' and row['style'] in expected_holdout:
                raise ValueError('Unseen style leaked into training/development')
        expected_styles = set(data['styles']) - (set(expected_holdout) if split != 'test' else set())
        if {r['style'] for r in rows} != expected_styles:
            raise ValueError('Missing diffusion partition styles')
    refs = manifest['inference_reference_pool']
    reference_names = [r['filename'] for r in refs]
    forbidden = {r['filename'] for s in ('development','test') for r in manifest['splits'][s]}
    if len(reference_names) != len(set(reference_names)) or forbidden.intersection(reference_names):
        raise ValueError('Inference reference leaks development/test clips')
    for row in refs:
        m=lookup[row['filename']]
        if row['style'] != m['style_name'] or row['frames'] != len(m['global_root_positions']):
            raise ValueError('Reference metadata mismatch')
    if {r['style'] for r in refs} != set(data['styles']):
        raise ValueError('Missing reference styles')
    samples=sum(r['windows'] for r in manifest['splits']['train'])
    expected_probs={r['filename']:r['windows']/samples for r in manifest['splits']['train']}
    sampling=manifest['sampling']
    if (sampling['training_windows'] != samples or sampling['updates_per_epoch'] != math.ceil(samples/config.batch_size)
        or sampling['total_updates'] != math.ceil(samples/config.batch_size)*config.epochs
        or sampling['clip_probabilities'] != expected_probs or sampling['stride'] != 5
        or sampling['replacement'] or not sampling['shuffle'] or sampling['drop_last']):
        raise ValueError('Diffusion sampling budget mismatch')
    return lookup


def apply_manifest(data, config, manifest, data_path):
    if digest(data_path) != manifest['data_sha256']:
        raise ValueError('Diffusion dataset file checksum mismatch')
    lookup=validate_manifest(data,config,manifest)
    result=dict(data)
    for dest,source in [('train_motions','train'),('development_motions','development'),('test_motions','test')]:
        result[dest]=[lookup[r['filename']] for r in manifest['splits'][source]]
    result['holdout_styles']=manifest['holdout_styles']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True);parser.add_argument('--classifier-manifest',required=True)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--protocol',choices=('all100','unseen90_10'),required=True)
    a=parser.parse_args()
    with open(a.data,'rb') as f:data=pickle.load(f)
    manifest=make_manifest(data,json.loads(Path(a.classifier_manifest).read_text()),Config.load(a.config),digest(a.data),a.protocol)
    validate_manifest(data,Config.load(a.config),manifest)
    with Path(a.output).open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(json.dumps(dict(protocol=a.protocol,manifest_sha256=json_hash(manifest),
        clips={s:len(r) for s,r in manifest['splits'].items()},holdout_styles=manifest['holdout_styles'],
        training_windows=manifest['sampling']['training_windows'],total_updates=manifest['sampling']['total_updates'])))


if __name__=='__main__':main()
