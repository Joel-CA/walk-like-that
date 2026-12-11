"""Inference-only pose attention ablation; production defaults remain unchanged."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from ..train_diffusion import load_checkpoint
from ..demo import motion_features
from ..models.attention import attention_bias
from ..data.motion_repr import heading
from ..inference.rollout import rollout
from ..inference.style_interpolation import slerp
from .style_blend_sweep import select_clip, posture, save_csv
from .style_history_ablation import continuity
from .foot_sliding import foot_sliding_stats
from .training_preview import render_comparison

BIASES=(-1.,-1.5,-2.)
WEIGHTS=(0.,.25,.5,.55,.6,.65,.7,.8,1.)
SEEDS=(2026,2027,2028)
PAIRS=(('Aeroplane','Dinosaur'),('Aeroplane','Zombie'),('Dinosaur','Zombie'))


@contextmanager
def pose_attention(model, weight):
    """Override only pose-history key columns at the transformer entrance."""
    if model.training or not np.isfinite(weight):raise ValueError('Need eval mode and finite bias')
    c=model.config;start=2+c.future_frames;stop=start+c.past_frames
    counts={'calls':0}
    def hook(module,args,kwargs):
        if model.training:raise ValueError('Diagnostic intervention cannot train')
        mask=kwargs['mask']
        expected=attention_bias(args[0].shape[1],1,start,stop+c.past_frames,2.,-1.,device=mask.device,dtype=mask.dtype)
        if not torch.equal(mask,expected):raise ValueError('Unexpected baseline attention layout or weights')
        altered=mask.clone();altered[:,start:stop]=weight
        delta=altered-expected;delta[:,start:stop]=0
        if torch.count_nonzero(delta):raise ValueError('Changed non-pose attention')
        kwargs=dict(kwargs,mask=altered);counts['calls']+=1
        return args,kwargs
    handle=model.encoder.register_forward_pre_hook(hook,with_kwargs=True)
    try:yield counts
    finally:handle.remove()


def metrics(result,model,names):
    f=result['features'];pos,local,p=posture(f,model.layout,names);fps=model.config.fps
    skip=fps;late=local[-2*fps:].mean(0)
    yaw=heading(model.layout.split(f)[1]);target=result['command_trajectory']
    angle=yaw-target[:,2];angle=torch.atan2(angle.sin(),angle.cos())
    row={k:float(v[skip:].mean()) for k,v in p.items()}
    row.update(command_position_error_cm=float((f[skip:,:2]-target[skip:,:2]).norm(dim=-1).mean()*100),
               command_yaw_error_deg=float(angle[skip:].abs().mean()*180/torch.pi),
               ankle_horizontal_speed_cm_frame=float(np.linalg.norm(np.diff(pos[skip:,[names.index('LeftAnkle'),names.index('RightAnkle')],:2],axis=0),axis=-1).mean()*100),
               **continuity(f.numpy(),pos,result['condition_call_start'].numpy(),fps))
    foot=foot_sliding_stats(pos[skip:],[names.index('LeftToe'),names.index('RightToe')],threshold=.02)
    row.update({'toe_'+k:v for k,v in foot.items()})
    return row,late,pos


def run(a):
    torch.set_num_threads(2);out=a.output;out.mkdir(parents=True,exist_ok=True)
    model,diffusion,saved=load_checkpoint(a.checkpoint,'cpu');c=model.config;model.eval()
    with a.data.open('rb') as f:data=pickle.load(f)
    assert saved['parents']==data['parent_indices'] and saved['joint_names']==data['joint_names']
    assert c.past_frames==10 and c.future_frames==20 and c.fps==30
    neutral=select_clip(data,'Neutral','FW');start=len(neutral['global_root_positions'])//2
    initial=motion_features(neutral,saved['parents'],start=start,length=c.past_frames,anchor=c.past_frames-1)
    straight=torch.tensor([.8,0.,0.]).repeat(4*c.fps,1)
    steering=torch.cat([torch.tensor(cmd).repeat(2*c.fps,1) for cmd in ((.8,0.,0.),(.8,0.,.6),(.8,0.,-.6),(.4,.2,0.))])
    manifest=dict(status='running',checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
        epoch=saved['epoch']+1,seeds=SEEDS,pose_biases=BIASES,difference_bias=-1.,style_bias=2.,weights=WEIGHTS,
        neutral=dict(filename=neutral['filename'],start=start),cases=[],straight_seconds=4,steering_seconds=8,warmup_seconds=4,
        steering_command_segments=[[.8,0.,0.],[.8,0.,.6],[.8,0.,-.6],[.4,.2,0.]],segment_seconds=2,
        steering_blend=.6,protocol='Independent Neutral-start weight grid; baseline endpoint warmups shared across biases for paired A/B history steering holds. '
        'Reset full CPU RNG before each scored rollout; bias variants must consume identical random streams. '
        'Generated history and corrected trajectories may diverge; this is an autoregressive intervention, not fixed-trajectory replay.',
        caveats='Development diagnostics on seen named styles. Mean-pose projection is not style accuracy. Toe-height sliding is a joint-centre proxy with coverage. '
        'No physics validation or paper-equivalence claim; no default or training changes.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];gaps=[];checks=[];controls=[];rng={};pictures={};archive_hashes={}
    def execute(case,seed,bias,kind,weight,mode,ref,latent,commands,state):
        key=(case,seed,kind,weight,mode);torch.manual_seed(seed)
        with pose_attention(model,bias) as count:
            result=rollout(model,diffusion,initial,ref,commands,latent_schedule=lambda _:latent,state=copy.deepcopy(state))
        after=torch.get_rng_state().clone()
        if key in rng:assert torch.equal(after,rng[key])
        else:rng[key]=after
        expected=len(result['condition_call_start'])*diffusion.steps
        assert count['calls']==expected and not model.encoder._forward_pre_hooks
        assert all(torch.isfinite(v).all() for v in result.values())
        base=dict(case=case,seed=seed,pose_bias=bias,kind=kind,weight=weight,history=mode)
        values,late,pos=metrics(result,model,saved['joint_names']);rows.append(dict(**base,**values))
        path=out/case/f'{kind}_seed{seed}_pose{bias:g}_B{weight:.2f}_{mode}.npz'
        np.savez_compressed(path,**{k:v.numpy() for k,v in result.items()},latent=latent.numpy(),late_pose=late,rng_after=after.numpy())
        archive_hashes[str(path.relative_to(out))]=hashlib.sha256(path.read_bytes()).hexdigest()
        checks.append(dict(**base,attention_calls=count['calls'],expected_calls=expected,rng_paired=True,finite=True))
        if seed==SEEDS[0]:pictures[case,kind,bias,weight,mode]=pos[-2*c.fps:]
        if bias==-1. and kind=='grid' and weight==.6:
            torch.manual_seed(seed)
            plain=rollout(model,diffusion,initial,ref,commands,latent_schedule=lambda _:latent,state=copy.deepcopy(state))
            assert all(torch.equal(result[k],plain[k]) for k in result)
            assert torch.equal(torch.get_rng_state(),after)
            controls.append(dict(case=case,seed=seed,max_error=0.,rng_equal=True))
        return late
    with torch.inference_mode():
        for styles in PAIRS:
            case='_'.join(styles);(out/case).mkdir(parents=True, exist_ok=True);refs=[];sources=[]
            for style in styles:
                m=select_clip(data,style,'FW');s=(len(m['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(m,saved['parents'],start=s,length=c.style_max))
                sources.append(dict(style=style,filename=m['filename'],start=s,length=c.style_max))
            la,lb=[model.encode_style(r[None]) for r in refs]
            manifest['cases'].append(dict(case=case,references=sources))
            for seed in SEEDS:
                warm={}
                for mode,z in [('A',la),('B',lb)]:
                    torch.manual_seed(seed+1000);state={}
                    warm_result=rollout(model,diffusion,initial,refs[0],straight,latent_schedule=lambda _:z,state=state)
                    warm[mode]=state
                    np.savez_compressed(out/case/f'warm_seed{seed}_{mode}.npz',**{k:v.numpy() for k,v in warm_result.items()},latent=z.numpy())
                poses={}
                for bias in BIASES:
                    for w in WEIGHTS:
                        latent=slerp(la,lb,w)
                        assert torch.allclose(latent.norm(dim=-1),torch.ones(1),atol=1e-5)
                        poses[bias,w]=execute(case,seed,bias,'grid',w,'Neutral',refs[0],latent,straight,{})
                    centers={}
                    for mode in ('A','B'):
                        centers[mode]=execute(case,seed,bias,'steering',.6,mode,refs[0],slerp(la,lb,.6),steering,warm[mode])
                    gaps.append(dict(case=case,seed=seed,pose_bias=bias,late_history_gap_cm=float(np.linalg.norm(centers['A']-centers['B'],axis=-1).mean()*100)))
                    save_csv(out/'metrics.csv',rows);save_csv(out/'history_gaps.csv',gaps);save_csv(out/'checks.csv',checks)
                    print(case,seed,bias,'complete',flush=True)
                # Baseline endpoints define a shared projection axis; separate own endpoints expose endpoint drift.
                origin=poses[-1.,0.];axis=poses[-1.,1.]-origin;denom=float((axis*axis).sum())
                assert denom>1e-8
                for r in rows:
                    if r['case']==case and r['seed']==seed and r['kind']=='grid':
                        pose=poses[r['pose_bias'],r['weight']]
                        r['endpoint_projection']=float(((pose-origin)*axis).sum()/denom)
                # Keep common CSV schema for grid and steering.
                for r in rows:r.setdefault('endpoint_projection',None)
                save_csv(out/'metrics.csv',rows)
            (out / case).mkdir(parents=True, exist_ok=True)
            for kind in ('grid','steering'):
                columns=[(.25,'Neutral'),(.6,'Neutral'),(.8,'Neutral')] if kind=='grid' else [(.6,'A'),(.6,'B')]
                render_comparison([[pictures[case,kind,b,w,m] for w,m in columns] for b in BIASES],
                    [[f'pose {b:g}: B {w:.0%}, {m} history' for w,m in columns] for b in BIASES],saved['parents'],out/case/f'{kind}.gif',c.fps,
                    f'{case} | difference -1, style +2 | seed2026 | final 2s of {4 if kind=="grid" else 8}s')
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save_csv(out/'controls.csv',controls)
    manifest.update(status='complete',scored_rollouts=len(rows),exact_controls=len(controls),archive_hashes=archive_hashes)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','output'):p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
