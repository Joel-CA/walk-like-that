"""Deterministic paper-scale schedule; command distribution is a declared assumption."""
import hashlib
import numpy as np

from ..data.reproduction_protocol import json_hash


def make_schedule(data_manifest, acceptance):
    styles=data_manifest['styles']
    refs={}
    for style in styles:
        rows=[r for r in data_manifest['inference_reference_pool'] if r['style']==style]
        rows=sorted(rows,key=lambda r:hashlib.sha256(('wlt-evaluation-v1:'+r['filename']).encode()).hexdigest())
        refs[style]=[dict(filename=r['filename'],start=(r['frames']-150)//2,length=150) for r in rows]
    return dict(version=1,styles=styles,dataset_identity=data_manifest['identity'],references=refs,
        classifier_sha256=acceptance['checkpoint_sha256'],classifier_acceptance_sha256=json_hash(acceptance),
        single=dict(seconds=1200,count=len(styles),seed_base=20261024,reference_index=0),
        transition=dict(seconds=10,switch_seconds=5,repeats=5,count=len(styles)*(len(styles)-1)*5,
                        seed_base=20261124,ordered_pairs=True),
        commands=dict(generator='numpy.PCG64',change_seconds=2,vx=[0.,1.2],vy=[-.3,.3],yaw_rate=[-.6,.6],
                      units='heading-local metres/second and radians/second',
                      status='random commands required by paper; ranges/cadence are implementation assumptions'),
        inference=dict(style_weight=2.,past_weight=-1.,correction=True),
        fps=30,common_history=dict(style='Neutral',reference_index=0,length=10),
        real_features='all nonoverlapping eight-frame windows of frozen classifier test clips',
        transition_success='any complete post-switch eight-frame window predicts destination, no extra deadline',
        transition_coverage='all directed pairs and five repetitions; missing outputs are incomplete, not failures',
        foot_metric='ankle-centre proxy; not measured heel geometry')


def cases(schedule, kind):
    if kind=='single':
        for i,style in enumerate(schedule['styles']):
            yield dict(id=f'single_{i:03d}',style=style,seconds=schedule['single']['seconds'],
                seed=schedule['single']['seed_base']+i,command_seed=schedule['single']['seed_base'],
                reference=schedule['references'][style][0])
    elif kind=='transition':
        for i,source in enumerate(schedule['styles']):
            for j,target in enumerate(schedule['styles']):
                if source==target:continue
                for repeat in range(schedule['transition']['repeats']):
                    seed=schedule['transition']['seed_base']+((i*len(schedule['styles'])+j)*5+repeat)
                    yield dict(id=f'transition_{i:03d}_{j:03d}_{repeat}',source_style=source,style=target,
                        repeat=repeat,seconds=schedule['transition']['seconds'],seed=seed,
                        switch_frame=round(schedule['transition']['switch_seconds']*schedule['fps']),
                        command_seed=schedule['transition']['seed_base']+repeat,
                        source_reference=schedule['references'][source][repeat%len(schedule['references'][source])],
                        reference=schedule['references'][target][repeat%len(schedule['references'][target])])
    else:raise ValueError('Unknown evaluation case kind')


def commands(schedule, case):
    spec=schedule['commands'];n=round(case['seconds']*schedule['fps'])
    stride=round(spec['change_seconds']*schedule['fps'])
    rng=np.random.Generator(np.random.PCG64(case['command_seed']))
    values=rng.uniform([spec[k][0] for k in ('vx','vy','yaw_rate')],
                       [spec[k][1] for k in ('vx','vy','yaw_rate')],size=((n+stride-1)//stride,3))
    return np.repeat(values,stride,axis=0)[:n].astype(np.float32)


def transition_result(predicted_labels, target_label, switch_frame, fps, window_frames=8):
    """Labels come from consecutive windows starting exactly at switch_frame."""
    labels=np.asarray(predicted_labels)
    if labels.ndim!=1 or not len(labels):raise ValueError('Missing post-switch classifier windows')
    hits=np.flatnonzero(labels==target_label)
    # Time when the first complete successful observation has been seen.
    latency=(int(hits[0])+1)*window_frames/fps if len(hits) else None
    return dict(success=bool(len(hits)),first_success_seconds=latency,
        post_switch_accuracy=float(np.mean(labels==target_label)),windows=len(labels),
        switch_frame=switch_frame,window_frames=window_frames)
