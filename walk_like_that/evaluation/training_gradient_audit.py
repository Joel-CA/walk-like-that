"""Controlled-dropout gradient probes; never applies an optimizer update."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..train_diffusion import load_checkpoint
from ..data.dataset import MotionDataset
from ..data.motion_repr import encode_motion, heading, forward_kinematics
from ..data.preprocess_amass import file_hash
from ..utils.rotation import quat_to_rotmat
from ..demo import motion_features
from ..models.losses import motion_loss, resolve_foot_indices
from .conditioning_audit import examples, gradient_rows
from .source_roundtrip import canonical_name
from .style_blend_sweep import save_csv

OUTLIER='008a8a909e9b95a1f24ed429fcd909e2dfd41446639fe0e5f01e7400060be525.npz'


@contextmanager
def controlled_mode(model, mode, masked):
    """Force keep/drop through the real mask path, retaining its RNG draw."""
    flags=[(m,m.training) for m in model.modules()];prob=model.config.past_mask_prob
    if mode not in ('train','eval'):raise ValueError('Unknown mode')
    try:
        model.train(mode=='train')
        if mode=='train':model.config.past_mask_prob=float(masked)
        yield
    finally:
        model.config.past_mask_prob=prob
        for module,flag in flags:module.training=flag


def conditioning(features,layout):
    """Norms before Gram-Schmidt normalization; small values amplify derivatives."""
    r=features[...,3:layout.joint_rot.stop].reshape(-1,layout.joints,6)
    a,b=r[...,:3],r[...,3:];an=a.norm(dim=-1);u=a/an.clamp_min(1e-8)[...,None]
    perp=b-(u*b).sum(-1)[...,None]*u;pn=perp.norm(dim=-1)
    flat=int(pn.argmin());frame,joint=divmod(flat,layout.joints)
    return dict(rotation_first_norm_min=float(an.min()),rotation_perpendicular_norm_min=float(pn.min()),
        rotation_perpendicular_norm_p05=float(torch.quantile(pn.flatten(),.05)),
        worst_frame=frame,worst_joint=joint)


def load_inputs(model,saved,a):
    dev=examples(model,saved,a.data,a.style_protocol,a.training_protocol,a.cache,a.amass_protocol)
    outlier=next(x for x in dev if x['name']==OUTLIER);outlier['partition']='development_outlier'
    c=model.config;sp=json.loads(a.style_protocol.read_text());ap=json.loads(a.amass_protocol.read_text())
    ds=MotionDataset(a.data,c,manifest=sp);by_style={}
    for m in ds.data['train_motions']:by_style.setdefault(m['style_name'],[]).append(m)
    ranked=sorted(by_style,key=lambda x:hashlib.sha256(('train_gradient_audit_v1/'+x).encode()).hexdigest())
    chosen=list(dict.fromkeys(['Aeroplane','Dinosaur','Neutral','Zombie']+ranked))[:12]
    result=[];membership=[]
    def add(source,name,group,ref,content,offsets,size):
        target=content[c.past_frames:][None];yaw=heading(model.layout.split(target)[1])
        result.append(dict(source=source,name=name,group=group,reference_start=0,reference_length=size,content_start=size,
            partition='train',past=content[:c.past_frames][None],target=target,reference=ref[None],offsets=offsets[None],
            trajectory=torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)))
    train_names={r['filename'] for r in sp['splits']['train']};dev_names={r['filename'] for r in sp['splits']['development']}
    for style in chosen:
        m=min(by_style[style],key=lambda x:hashlib.sha256(('train_gradient_clip_v1/'+canonical_name(x['filename'])).encode()).hexdigest())
        name=canonical_name(m['filename']);assert name in train_names and name not in dev_names
        size=min(c.style_max,len(m['global_root_positions'])-c.past_frames-c.future_frames)
        assert size>=c.style_min
        add('100style',name,style,motion_features(m,ds.parents,0,size),
            motion_features(m,ds.parents,size,c.past_frames+c.future_frames,anchor=c.past_frames-1),torch.as_tensor(m['offsets']),size)
        membership.append(dict(source='100style',name=name,partition='train'))
    cm=json.loads((a.cache/'manifest.json').read_text());entries={e['path']:e for e in cm['entries']}
    selected=json.loads((a.training_cache/'selected.json').read_text());assert len(selected)==12
    for e in selected:
        name=e['path'];assert e==entries[name] and name in ap['splits']['train'] and name not in ap['splits']['development']
        path=(a.training_cache/name).resolve();assert path.is_relative_to(a.training_cache.resolve()) and file_hash(path)==e['sha256']
        with np.load(path) as d:
            assert d['parents'].tolist()==saved['parents'] and float(d['fps'])==c.fps
            root=torch.from_numpy(d['global_root_positions']).float();q=torch.from_numpy(d['local_quaternions']).float();off=torch.from_numpy(d['offsets']).float()
        assert torch.isfinite(q).all() and torch.allclose(q.norm(dim=-1),torch.ones(q.shape[:-1]),atol=1e-4)
        size=min(c.style_max,len(root)-c.past_frames-c.future_frames);length=c.past_frames+c.future_frames
        ref=encode_motion(quat_to_rotmat(q[:size]),root[:size],off,saved['parents'],0)
        content=encode_motion(quat_to_rotmat(q[size:size+length]),root[size:size+length],off,saved['parents'],c.past_frames-1)
        add('amass',name,e['sources'][0]['path'].split('/')[0],ref,content,off,size)
        membership.append(dict(source='amass',name=name,partition='train',sha256=e['sha256'],aliases=e['sources']))
    assert OUTLIER in ap['splits']['development'] and OUTLIER not in ap['splits']['train']
    entry=entries[OUTLIER];assert file_hash(a.cache/OUTLIER)==entry['sha256']
    membership.append(dict(source='amass',name=OUTLIER,partition='development_outlier',sha256=entry['sha256'],aliases=entry['sources']))
    return [outlier]+result,membership


def precision_probe(pred,target,model,offsets,parents):
    values={};grads={}
    for dtype,label in ((torch.float32,'float32'),(torch.float64,'float64')):
        x=pred.detach().to(dtype).requires_grad_()
        ls=motion_loss(x,target.to(dtype),model.layout,offsets.to(dtype),parents,model.config)
        g=torch.autograd.grad(ls['geometry'],x)[0].double()
        grads[label]=g;values[label]=dict(geometry=float(ls['geometry']),geometry_output_gradient_norm=float(g.norm()))
    values['relative_gradient_difference']=float((grads['float32']-grads['float64']).norm()/grads['float64'].norm().clamp_min(1e-12))
    return values


def run(a):
    torch.set_num_threads(2);out=a.output;out.mkdir(parents=True,exist_ok=False)
    model,diffusion,saved=load_checkpoint(a.checkpoint,'cpu');model.eval()
    c=model.config;c.foot_indices=resolve_foot_indices(c,saved['joint_names'])
    items,membership=load_inputs(model,saved,a)
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    manifest=dict(status='running',checkpoint_sha256=file_hash(a.checkpoint),source_sha256=file_hash(Path(__file__)),
        input_hashes={str(p):file_hash(p) for p in (a.style_protocol,a.training_protocol,a.amass_protocol,a.cache/'manifest.json',a.training_cache/'selected.json')},
        config=saved['config'],memberships=membership,examples=[{k:v for k,v in x.items() if not torch.is_tensor(v)} for x in items],
        eval_noise_seeds=[101],train_noise_seeds=[101,202],dropout_seeds=[701,702,703],timesteps=[0,7],
        caveat='Single-example checkpoint gradients, no optimizer updates. Training mode includes dropout but is not the original minibatch gradient or Adam step. '
        'Masks forced to compare branches; original 15% configuration restored. Development outlier kept separate from training-only summaries.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];grads=[];checks=[];precision={};target_checks=[]
    old=list(csv.DictReader((a.prior/'gradients.csv').open()));reproductions=[]
    for i,x in enumerate(items):
        target=x['target'];tr,rr,joints,pos,_=model.layout.split(target)
        fk,_=forward_kinematics(torch.cat((rr.unsqueeze(-3),joints),-3),tr,x['offsets'][:,None],saved['parents'])
        target_checks.append(dict(name=x['name'],partition=x['partition'],fk_explicit_max_error=float((fk-pos).abs().max()),**conditioning(target,model.layout)))
        assert (fk-pos).abs().max()<1e-5
        for mode in ('eval','train'):
            seeds=manifest['eval_noise_seeds'] if mode=='eval' else manifest['train_noise_seeds']
            drops=[701] if mode=='eval' else manifest['dropout_seeds']
            for noise_seed in seeds:
                for t in manifest['timesteps']:
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(noise_seed);times=torch.tensor([t]);noisy=diffusion.q_sample(target/model.scale,times)
                    for drop_seed in drops:
                        pair={}
                        for masked in (False,True):
                            base=dict(source=x['source'],name=x['name'],group=x['group'],partition=x['partition'],mode=mode,
                                      noise_seed=noise_seed,dropout_seed=drop_seed,timestep=t,history='masked' if masked else 'present')
                            with torch.random.fork_rng(devices=[]),controlled_mode(model,mode,masked):
                                torch.manual_seed(drop_seed)
                                pred=model(noisy,times,x['past'],x['trajectory'],x['reference'],mask_past=masked if mode=='eval' else False)*model.scale
                                after=torch.get_rng_state().clone();pair[masked]=after
                                ls=motion_loss(pred,target,model.layout,x['offsets'],saved['parents'],c)
                                gs=gradient_rows(model,ls,base);grads.extend(gs)
                                cond=conditioning(pred.detach(),model.layout)
                                geometry_output_grad=torch.autograd.grad(ls['geometry'],pred,retain_graph=True)[0]
                                total=next(r for r in gs if r['term']=='loss')
                                row=dict(**base,**{k:float(v.detach()) for k,v in ls.items()},**cond,
                                    geometry_output_gradient_norm=float(geometry_output_grad.norm()),
                                    total_gradient_norm=total['all_gradient_norm'],style_gradient_norm=total['style_gradient_norm'])
                                assert all(np.isfinite(v) for v in row.values() if isinstance(v,float))
                                rows.append(row)
                                if x['name']==OUTLIER and mode=='eval' and t==7 and masked:
                                    for g in gs:
                                        prior=next(r for r in old if r['name']==OUTLIER and r['timestep']=='7' and r['history']=='masked' and r['term']==g['term'])
                                        for k in ('weighted_value','all_gradient_norm','style_gradient_norm'):
                                            assert np.isclose(g[k],float(prior[k]),rtol=2e-5,atol=1e-7)
                                    reproductions.append(dict(name=OUTLIER,terms=len(gs),matches_prior=True))
                                    precision=precision_probe(pred,target,model,x['offsets'],saved['parents'])
                                    np.savez_compressed(out/'outlier_eval_t7_masked.npz',prediction=pred.detach().numpy(),target=target.numpy(),
                                        reference=x['reference'].numpy(),past=x['past'].numpy(),geometry_output_gradient=geometry_output_grad.detach().numpy())
                        if mode=='train':
                            assert torch.equal(pair[False],pair[True])
                            checks.append(dict(name=x['name'],noise_seed=noise_seed,dropout_seed=drop_seed,timestep=t,rng_paired=True))
        save_csv(out/'probes.csv',rows);save_csv(out/'gradients.csv',grads);save_csv(out/'pair_checks.csv',checks)
        print(i+1,len(items),x['partition'],x['group'],'verified',flush=True)
    assert c.past_mask_prob==saved['config']['past_mask_prob'] and not model.training
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    (out/'outlier_precision.json').write_text(json.dumps(precision,indent=2)+'\n')
    (out/'target_integrity.json').write_text(json.dumps(target_checks,indent=2)+'\n')
    manifest.update(status='complete',probes=len(rows),gradient_rows=len(grads),paired_rng_checks=len(checks),prior_controls=reproductions,
                    model_state_unchanged=True,parameter_gradients_unmodified=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','style-protocol','training-protocol','cache','amass-protocol','training-cache','prior','output'):
        p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
