"""Fresh-model bounded learning/contact check for the documented candidate loss."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from .benchmark import digest, evaluation_state
from .source_roundtrip import canonical_name
from ..config import Config
from ..data.motion_repr import heading, forward_kinematics
from ..demo import motion_features
from ..models.diffusion_model import MotionModel
from ..models.gaussian_diffusion import GaussianDiffusion
from ..models.losses import motion_loss, resolve_foot_indices, objective_provenance


def run(data_path, windows_path, config_path, output, updates=500, device='cpu'):
    if updates < 1: raise ValueError('Positive update count required')
    output=Path(output)
    if output.exists(): raise ValueError('Refusing to overwrite a sanity run')
    c=Config.load(config_path)
    if c.loss_version != 'camdm_adapted_v1': raise ValueError('Sanity requires the versioned candidate objective')
    audit=json.loads(Path(windows_path).read_text());sha=digest(data_path)
    if audit['data_sha256'] != sha: raise ValueError('Audit/data checksum mismatch')
    with open(data_path,'rb') as f:data=pickle.load(f)
    motions={canonical_name(m['filename']):m for m in data['train_motions']}
    c.foot_indices=resolve_foot_indices(c,data['joint_names'])
    torch.manual_seed(c.seed)
    model=MotionModel(len(data['parent_indices']),c).to(device)
    diffusion=GaussianDiffusion(c.diffusion_steps).to(device)
    rows=audit['training_examples'];examples=[];contacts=[]
    for row in rows:
        m=motions[canonical_name(row['filename'])]
        if row['style'] != m['style_name'] or row['style'] in data['holdout_styles']:
            raise ValueError('Sanity cases must be training styles')
        a=row['start'];b=row['reference_start'];length=c.past_frames+c.future_frames
        size=row['reference_length'];n=len(m['global_root_positions'])
        if not (0<=a<a+length<=n and 0<=b<b+size<=n and (a+length<=b or b+size<=a)):
            raise ValueError('Audit cases must be in bounds and reference/target disjoint')
        content=motion_features(m,data['parent_indices'],a,length,c.past_frames-1)
        reference=motion_features(m,data['parent_indices'],b,size)
        examples.append((content,reference,torch.as_tensor(m['offsets'])))
    content=torch.stack([r[0] for r in examples]).to(device)
    reference=torch.nn.utils.rnn.pad_sequence([r[1] for r in examples],batch_first=True).to(device)
    sizes=torch.tensor([len(r[1]) for r in examples],device=device)
    mask=torch.arange(reference.shape[1],device=device)[None]>=sizes[:,None]
    offsets=torch.stack([r[2] for r in examples]).to(device)
    past,target=content[:,:c.past_frames],content[:,c.past_frames:]
    yaw=heading(model.layout.split(target)[1])
    trajectory=torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)
    root,rot,joints,_,_=model.layout.split(target)
    fk,_=forward_kinematics(torch.cat((rot.unsqueeze(-3),joints),-3),root,offsets[:,None],data['parent_indices'])
    displacement=torch.diff(fk[:,:,c.foot_indices],dim=1).norm(dim=-1)
    selected=displacement<=.01
    for row,points,sel in zip(rows,fk[:,:,c.foot_indices],selected):
        heights=points[1:,:,2]
        contacts.append(dict(**row,contact_fraction=float(sel.float().mean()),
            height_contact_fraction=float((heights<.01).float().mean()),
            selected_mean_height_m=float(heights[sel].mean()) if sel.any() else None))
    if not selected.any(): raise ValueError('Candidate contact supervision is entirely inactive')
    output.mkdir(parents=True)
    protocol=dict(config=c.to_dict(),objective=objective_provenance(c),dataset_sha256=sha,
        audit_sha256=digest(windows_path),cases=rows,updates=updates,batch_size=8,
        evaluation_seeds=[101,202],evaluation_timesteps=[0,c.diffusion_steps-1],
        gate='final fresh-noise mean feature MSE <= 0.8 * initial; finite gradients and nonzero contact coverage',
        purpose='learning sanity on fixed training targets; not unseen-style or full baseline performance')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (output/'contacts.json').write_text(json.dumps(contacts,indent=2,allow_nan=False)+'\n')
    optimizer=torch.optim.Adam(model.parameters(),lr=c.learning_rate)
    def evaluate():
        scores=[]
        with evaluation_state(model):
            for seed in protocol['evaluation_seeds']:
                noise=torch.randn(target.shape,generator=torch.Generator().manual_seed(seed)).to(device)
                for t in protocol['evaluation_timesteps']:
                    for start in range(0,len(target),8):
                        s=slice(start,start+8);times=torch.full((len(target[s]),),t,device=device,dtype=torch.long)
                        noisy=diffusion.q_sample(target[s],times,noise[s])
                        pred=model(noisy,times,past[s],trajectory[s],reference[s],mask[s])
                        mse=(pred-target[s]).square().mean((1,2)).cpu().tolist()
                        scores.extend(dict(case=start+i,seed=seed,t=t,mse=v) for i,v in enumerate(mse))
        return dict(mean_mse=float(np.mean([r['mse'] for r in scores])),records=scores)
    initial=evaluate();history=[];reports=[dict(update=0,**initial)];gradient_audit=[]
    started=time.monotonic()
    for step in range(1,updates+1):
        model.train();ids=torch.randint(len(target),(8,),device=device)
        times=torch.randint(c.diffusion_steps,(len(ids),),device=device)
        noisy=diffusion.q_sample(target[ids],times)
        pred=model(noisy,times,past[ids],trajectory[ids],reference[ids],mask[ids])
        losses=motion_loss(pred,target[ids],model.layout,offsets[ids],data['parent_indices'],c)
        if not all(torch.isfinite(v) for v in losses.values()): raise FloatingPointError('Nonfinite loss')
        if step in (1,updates):
            for term in ('reconstruction','rotation_velocity','fk_velocity','geometry','consistency','foot'):
                grads=torch.autograd.grad(losses[term],tuple(model.parameters()),retain_graph=True,allow_unused=True)
                norm=sum(g.square().sum() for g in grads if g is not None).sqrt()
                if not torch.isfinite(norm):raise FloatingPointError('Nonfinite component gradient')
                gradient_audit.append(dict(update=step,term=term,value=float(losses[term].detach()),gradient_norm=float(norm)))
        optimizer.zero_grad();losses['loss'].backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite training gradient')
        optimizer.step()
        history.append(dict(update=step,**{k:float(v.detach()) for k,v in losses.items()}))
        if step % 100 == 0 or step == updates:
            report=evaluate();reports.append(dict(update=step,**report))
            print(f'Sanity update {step}/{updates}: fresh-noise MSE {report["mean_mse"]:.6f}',flush=True)
    result=dict(status='complete',updates=updates,elapsed_seconds=time.monotonic()-started,
        initial_mse=initial['mean_mse'],final_mse=reports[-1]['mean_mse'],
        mse_ratio=reports[-1]['mean_mse']/initial['mean_mse'],
        learning_gate_pass=reports[-1]['mean_mse']<=.8*initial['mean_mse'],
        contact_fraction=float(selected.float().mean()),objective=objective_provenance(c),
        dataset_sha256=sha,protocol_sha256=digest(output/'protocol.json'),
        device=device,torch_version=torch.__version__,diagnostic_only=True)
    for name,value in [('result',result),('history',history),('evaluations',reports),('gradients',gradient_audit)]:
        (output/f'{name}.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    torch.save(dict(model=model.state_dict(),config=c.to_dict(),parents=data['parent_indices'],
        joint_names=data['joint_names'],holdout_styles=data['holdout_styles'],styles=data['styles'],
        offsets=data['train_motions'][0]['offsets'],objective=objective_provenance(c),dataset_sha256=sha,
        diagnostic_only=True,diagnostic_updates=updates,epoch=-1,step=updates),output/'diagnostic.pt')
    print(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','windows','config','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--updates',type=int,default=500);p.add_argument('--device',default='cpu')
    a=p.parse_args();run(a.data,a.windows,a.config,a.output,a.updates,a.device)


if __name__=='__main__':main()
