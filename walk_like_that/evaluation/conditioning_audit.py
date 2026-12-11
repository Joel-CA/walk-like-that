"""Checkpoint-bound development probes of history masking and loss gradients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..train_diffusion import load_checkpoint
from ..data.dataset import MotionDataset
from ..data.amass_protocol import validate_protocol
from ..data.preprocess_amass import file_hash, identity
from ..data.reproduction_protocol import json_hash
from ..data.motion_repr import encode_motion, heading, motion_differences
from ..utils.rotation import quat_to_rotmat
from ..demo import motion_features
from ..models.losses import motion_loss, resolve_foot_indices
from .source_roundtrip import canonical_name
from .style_blend_sweep import save_csv


def verify_masking(model, past, samples=4096):
    """Observe real training-path projection inputs, stopping before attention."""
    class Captured(Exception):
        pass
    c=model.config; observed={}; counts=[]; was_training=model.training
    def pose_hook(module,args):observed['pose']=args[0].detach().clone()
    def delta_hook(module,args):
        observed['delta']=args[0].detach().clone()
        raise Captured()
    handles=[model.past.register_forward_pre_hook(pose_hook),model.difference.register_forward_pre_hook(delta_hook)]
    try:
        model.train()
        with torch.no_grad(),torch.random.fork_rng(devices=[]):
            torch.manual_seed(90210)
            for start in range(0,samples,128):
                h=past.expand(min(128,samples-start),-1,-1).clone();n=len(h)
                assert h.abs().sum()>0
                try:
                    model(torch.zeros(n,c.future_frames,model.layout.dim),torch.zeros(n,dtype=torch.long),h,
                          torch.zeros(n,c.future_frames,4),latent=torch.zeros(n,c.latent_dim))
                except Captured:pass
                else:raise AssertionError('Projection hooks not reached')
                masked=(observed['pose']==0).flatten(1).all(1)
                expected=(~masked)[:,None,None]
                assert torch.equal(observed['pose'],h/model.scale*expected)
                assert torch.equal(observed['delta'],motion_differences(h,model.layout)/model.scale*expected)
                counts.extend(masked.tolist())
    finally:
        for h in handles:h.remove()
        model.train(was_training)
    return dict(seed=90210,samples=len(counts),masked=sum(counts),fraction=sum(counts)/len(counts),
                configured_probability=c.past_mask_prob,shared_pose_difference_mask=True,
                note='Fresh observed training-path draws; not historical epoch mask telemetry. Forward stopped before attention.')


def examples(model,saved,data,style_protocol,training_protocol,cache,amass_protocol):
    c=model.config; sp=json.loads(style_protocol.read_text());ap=json.loads(amass_protocol.read_text())
    tp=json.loads(training_protocol.read_text())
    assert json_hash(tp)==saved['data_protocol_sha256']
    # Local/cluster pickle serialization differs; all numerical identity and split fields must match.
    assert {k:v for k,v in sp.items() if k!='data_sha256'}=={k:v for k,v in tp.items() if k!='data_sha256'}
    ds=MotionDataset(data,c,manifest=sp)
    assert ds.parents==saved['parents'] and ds.data['joint_names']==saved['joint_names']
    cm=json.loads((cache/'manifest.json').read_text())
    assert validate_protocol(ap,cm,file_hash(cache/'manifest.json'))==saved['joint_protocol']['partition_sha256']
    assert file_hash(cache/'manifest.json')==saved['joint_protocol']['amass_manifest_sha256']
    lookup={canonical_name(m['filename']):m for m in ds.data['development_motions']}
    train={canonical_name(m['filename']) for m in ds.data['train_motions']}
    names=sorted(lookup,key=lambda n:hashlib.sha256(('conditioning_audit_v1/'+n).encode()).hexdigest())
    mandatory=[n for n in names if lookup[n]['style_name'] in ('Aeroplane','Dinosaur','Neutral','Zombie')]
    chosen=list(dict.fromkeys(mandatory+names))[:12];result=[]
    def add(source,name,group,root,q,offsets,parents,content=None,reference=None):
        length=c.past_frames+c.future_frames;size=min(c.style_max,len(root)-length)
        assert size>=c.style_min and parents==saved['parents']
        if content is None:
            reference=encode_motion(quat_to_rotmat(q[:size]),root[:size],offsets,parents,0)
            content=encode_motion(quat_to_rotmat(q[size:size+length]),root[size:size+length],offsets,parents,c.past_frames-1)
        target=content[c.past_frames:][None];yaw=heading(model.layout.split(target)[1])
        result.append(dict(source=source,name=name,group=group,reference_start=0,reference_length=size,content_start=size,
                           past=content[:c.past_frames][None],target=target,reference=reference[None],offsets=offsets[None],
                           trajectory=torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)))
    for name in chosen:
        assert name not in train
        m=lookup[name];size=min(c.style_max,len(m['global_root_positions'])-c.past_frames-c.future_frames)
        add('100style',name,m['style_name'],m['global_root_positions'],None,torch.as_tensor(m['offsets']),ds.parents,
            motion_features(m,ds.parents,size,c.past_frames+c.future_frames,anchor=c.past_frames-1),motion_features(m,ds.parents,0,size))
    entries={e['path']:e for e in cm['entries']}
    for subset,names in sorted(ap['development_probes'].items()):
        for name in names[:2]:
            assert name in ap['splits']['development'] and name not in ap['splits']['train']
            path=(cache/name).resolve();assert path.is_relative_to(cache.resolve())
            assert file_hash(path)==entries[name]['sha256']
            with np.load(path,allow_pickle=False) as d:
                assert float(d['fps'])==c.fps
                add('amass',name,subset,torch.from_numpy(d['global_root_positions']).float(),
                    torch.from_numpy(d['local_quaternions']).float(),torch.from_numpy(d['offsets']).float(),d['parents'].tolist())
    return result


def weights(c):
    return dict(reconstruction=1.,velocity=c.velocity_weight,geometry=c.geometry_weight,
                consistency=c.consistency_weight,foot=c.foot_weight)


def gradient_rows(model, losses, base):
    params=tuple(model.parameters());style={id(p) for p in model.style_encoder.parameters()};rows=[]
    for name,weight in {**weights(model.config),'loss':1.}.items():
        value=losses[name]*weight
        grads=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        norms={}
        for group in ('all','style','decoder'):
            terms=[g.detach().square().sum() for p,g in zip(params,grads) if g is not None and
                   (group=='all' or (id(p) in style)==(group=='style'))]
            norms[group+'_gradient_norm']=float(torch.stack(terms).sum().sqrt()) if terms else 0.
        rows.append(dict(**base,term=name,weighted_value=float(value.detach()),**norms))
    return rows


def run(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=False)
    model,diffusion,saved=load_checkpoint(args.checkpoint,'cpu');model.eval();c=model.config
    assert c.loss_version=='camdm_adapted_v1'
    c.foot_indices=resolve_foot_indices(c,saved['joint_names'])
    items=examples(model,saved,args.data,args.style_protocol,args.training_protocol,args.cache,args.amass_protocol)
    masking=verify_masking(model,items[0]['past'])
    metadata=[{k:v for k,v in x.items() if not torch.is_tensor(v)} for x in items]
    manifest=dict(status='running',checkpoint_sha256=file_hash(args.checkpoint),epoch=saved['epoch']+1,
        config=saved['config'],scale=float(model.scale),objective=saved['objective'],masking=masking,examples=metadata,
        seeds=[101,202],timesteps=list(range(c.diffusion_steps)),attention_biases=dict(style=0,past=0),
        input_hashes={str(p):file_hash(p) for p in (args.style_protocol,args.training_protocol,args.amass_protocol,args.cache/'manifest.json')},
        source_sha256=file_hash(Path(__file__)),
        caveat='Development subset, deterministic eval-mode denoising/gradients with training attention biases; '
        'not historical training gradients, rollout quality, or test-set metrics. Swapped references may be out of distribution.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];grads=[]
    for i,x in enumerate(items):
        # Deterministic donor from a different group within the same data source.
        donor=next(y for y in items[i+1:]+items[:i] if y['source']==x['source'] and y['group']!=x['group'])
        for seed in manifest['seeds']:
            for t in manifest['timesteps']:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed);times=torch.tensor([t]);noisy=diffusion.q_sample(x['target']/model.scale,times)
                base=dict(source=x['source'],name=x['name'],group=x['group'],seed=seed,timestep=t)
                for masked in (False,True):
                    for swapped in (False,True):
                        ref=donor['reference'] if swapped else x['reference']
                        need_grad=seed==101 and t in (0,c.diffusion_steps-1) and not swapped
                        with torch.set_grad_enabled(need_grad),torch.random.fork_rng(devices=[]):
                            torch.manual_seed(701)
                            pred=model(noisy,times,x['past'],x['trajectory'],ref,mask_past=masked)*model.scale
                            ls=motion_loss(pred,x['target'],model.layout,x['offsets'],saved['parents'],c)
                            assert all(torch.isfinite(v).all() for v in ls.values())
                            condition=dict(**base,history='masked' if masked else 'present',reference='swapped' if swapped else 'matched')
                            row=dict(**condition,reference_donor=donor['name'] if swapped else x['name'],**{k:float(v.detach()) for k,v in ls.items()})
                            for k,w in weights(c).items():row['weighted_'+k]=row[k]*w
                            assert abs(sum(row['weighted_'+k] for k in weights(c))-row['loss'])<1e-5
                            rows.append(row)
                            if need_grad:grads.extend(gradient_rows(model,ls,condition))
        save_csv(out/'probes.csv',rows);save_csv(out/'gradients.csv',grads)
        print(i+1,len(items),x['source'],x['group'],'verified',flush=True)
    summary=[]
    for source in ('100style','amass'):
        for t in manifest['timesteps']:
            for history in ('present','masked'):
                for reference in ('matched','swapped'):
                    rs=[r for r in rows if r['source']==source and r['timestep']==t and r['history']==history and r['reference']==reference]
                    keys=['loss','reconstruction','contact_fraction']+['weighted_'+k for k in weights(c)]
                    summary.append(dict(source=source,timestep=t,history=history,reference=reference,n=len(rs),
                                        **{k:float(np.mean([r[k] for r in rs])) for k in keys}))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    manifest.update(status='complete',probe_rows=len(rows),gradient_rows=len(grads))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','style-protocol','training-protocol','cache','amass-protocol','output'):
        p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
