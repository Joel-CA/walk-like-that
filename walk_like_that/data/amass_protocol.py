"""Frozen source-folder partitions for AMASS; folder groups are not verified person IDs."""
import hashlib
import math
from collections import defaultdict
from .preprocess_amass import file_hash, identity

RULE = 'source_folder_hash_5pct_v1'
EXCLUDED_PATH = 'KIT/9/WalkingStraightBackwards08_poses.npz'
EXCLUDED_SHA = 'bd011ff106991abce4db951ba747ff061438539bddfd099ff37c24105480df70'


def build_protocol(manifest, manifest_sha256, source_root=None):
    if manifest.get('status') != 'complete': raise ValueError('Cache must be complete')
    exclusions=[]
    if manifest.get('errors'):
        if manifest['errors'] != [dict(path=EXCLUDED_PATH,error='Invalid AMASS translation/length')]:
            raise ValueError('Unreviewed AMASS conversion errors')
        if source_root is None or file_hash(source_root/EXCLUDED_PATH) != EXCLUDED_SHA:
            raise ValueError('Reviewed exclusion source hash differs')
        import numpy as np
        with np.load(source_root/EXCLUDED_PATH,allow_pickle=False) as d:
            if d['poses'].shape != (1,156) or d['trans'].shape != (1,3):
                raise ValueError('Reviewed exclusion is not a one-frame clip')
        exclusions=[dict(path=EXCLUDED_PATH,sha256=EXCLUDED_SHA,reason='one frame; cannot form a training window')]
    groups=defaultdict(set)
    for e in manifest['entries']:
        for source in e['sources']:
            parts=source['path'].split('/')
            if len(parts)<3: raise ValueError('Missing source-folder group')
            groups[parts[0]].add(parts[1])
    held={}
    for subset,folders in sorted(groups.items()):
        ranked=sorted(folders,key=lambda s:hashlib.sha256(('wlt-amass-dev-proposal-v1/'+subset+'/'+s).encode()).hexdigest())
        held[subset]=ranked[:max(1,math.ceil(.05*len(ranked)))] if len(ranked)>1 else []
    splits={'train':[],'development':[]}; probes=defaultdict(list)
    for e in manifest['entries']:
        # All aliases follow the holdout if any alias belongs to a development group.
        dev=any(s['path'].split('/')[1] in held[s['path'].split('/')[0]] for s in e['sources'])
        splits['development' if dev else 'train'].append(e['path'])
        if dev and e['frames']>=60: probes[e['sources'][0]['path'].split('/')[0]].append(e['path'])
    return dict(version=1,rule=RULE,cache_manifest_sha256=manifest_sha256,accepted_exclusions=exclusions,
        grouping='source folder; biological subject independence across collections unverified',
        development_groups=held,splits={k:sorted(v) for k,v in splits.items()},
        development_probes={k:sorted(v)[:20] for k,v in sorted(probes.items())},
        evaluation=dict(seeds=[101,202],timesteps='first_and_last',reference_max_frames=150,content_frames=30))


def validate_protocol(protocol, manifest, manifest_sha256):
    if protocol.get('version')!=1 or protocol.get('rule')!=RULE or protocol['cache_manifest_sha256']!=manifest_sha256:
        raise ValueError('AMASS partition/cache identity differs')
    splits=protocol['splits'];train=set(splits['train']);dev=set(splits['development'])
    paths={e['path'] for e in manifest['entries']}
    if len(paths)!=len(manifest['entries']) or not train or not dev or train&dev or train|dev!=paths:
        raise ValueError('AMASS partitions overlap or omit cache entries')
    if len(train)!=len(splits['train']) or len(dev)!=len(splits['development']):raise ValueError('Duplicate partition entries')
    aliases={}
    for e in manifest['entries']:
        split='train' if e['path'] in train else 'development'
        for s in e['sources']:
            group=tuple(s['path'].split('/')[:2])
            if group in aliases and aliases[group]!=split:raise ValueError('Source-folder leakage')
            aliases[group]=split
    for subset,probes in protocol['development_probes'].items():
        if not probes or len(set(probes))!=len(probes) or not set(probes)<=dev:raise ValueError('Development probe leakage')
    if manifest.get('errors'):
        expected=[dict(path=EXCLUDED_PATH,sha256=EXCLUDED_SHA,reason='one frame; cannot form a training window')]
        if manifest['errors']!=[dict(path=EXCLUDED_PATH,error='Invalid AMASS translation/length')] or protocol['accepted_exclusions']!=expected:
            raise ValueError('Unreviewed AMASS exclusions')
    return identity(protocol)
