"""Fixed training-only gradient and ankle-contact audit before loss ablations."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from .benchmark import digest
from ..config import Config
from ..demo import motion_features
from ..data.motion_repr import heading
from ..models.losses import motion_loss
from ..train_diffusion import load_checkpoint


def audit(checkpoint, data_path, output, device='cpu'):
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    with open(data_path, 'rb') as handle:
        data = pickle.load(handle)
    if saved['joint_names'] != data['joint_names'] or saved['parents'] != data['parent_indices']:
        raise ValueError('Audit skeleton differs')
    config = model.config
    styles = sorted(set(data['styles'])-set(data['holdout_styles']))
    chosen = list(dict.fromkeys([s for s in ('Neutral','Zombie','Chicken','Old') if s in styles]+
                               [styles[i] for i in np.linspace(0,len(styles)-1,12,dtype=int)]))
    examples, rows = [], []
    for style in chosen:
        motions = sorted([m for m in data['train_motions'] if m['style_name']==style],key=lambda m:m['filename'])
        motion = next((m for m in motions if Path(m['filename']).stem.endswith('_FW')),motions[0])
        n = len(motion['global_root_positions'])
        for fraction in (.3,.65):
            start = int((n-config.past_frames-config.future_frames)*fraction)
            size = min(config.style_max,start)
            if size < config.style_min:
                raise ValueError('Audit requires disjoint training references')
            content = motion_features(motion,data['parent_indices'],start=start,
                                      length=config.past_frames+config.future_frames,anchor=config.past_frames-1)
            reference = motion_features(motion,data['parent_indices'],start=0,length=size)
            examples.append((content,reference,torch.as_tensor(motion['offsets'])))
            rows.append(dict(style=style,filename=motion['filename'],start=start,reference_start=0,reference_length=size))
    feet = [i for i,n in enumerate(data['joint_names']) if any(k in n.lower() for k in ('ankle','foot'))]
    if not feet: raise ValueError('No contact markers')
    params = tuple(model.parameters()); style_ids = {id(p) for p in model.style_encoder.parameters()}
    terms, contacts, pictures = [], [], []
    was_training = model.training
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(6241); model.train()
            for start in range(0,len(examples),8):
                batch = examples[start:start+8]
                content = torch.stack([b[0] for b in batch]).to(device)
                references = torch.nn.utils.rnn.pad_sequence([b[1] for b in batch],batch_first=True).to(device)
                lengths = torch.tensor([len(b[1]) for b in batch],device=device)
                mask = torch.arange(references.shape[1],device=device)[None]>=lengths[:,None]
                offsets = torch.stack([b[2] for b in batch]).to(device)
                past,target = content[:,:config.past_frames],content[:,config.past_frames:]
                yaw = heading(model.layout.split(target)[1])
                trajectory = torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)
                times = torch.arange(start,start+len(batch),device=device)%config.diffusion_steps
                noisy = diffusion.q_sample(target/model.scale,times)
                prediction = model(noisy,times,past,trajectory,references,mask)*model.scale
                all_losses = {}
                for mode in ('height','velocity'):
                    c = Config(**config.to_dict()); c.foot_contact_mode=mode; c.foot_indices=feet
                    losses = motion_loss(prediction,target,model.layout,offsets,data['parent_indices'],c)
                    if mode=='height': all_losses.update({k:v for k,v in losses.items() if k not in ('loss','contact_fraction')})
                    else: all_losses['foot_velocity']=losses['foot']
                for name,value in all_losses.items():
                    grads = torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
                    norm = sum(g.square().sum() for g in grads if g is not None).sqrt()
                    style_norm = sum(g.square().sum() for p,g in zip(params,grads) if g is not None and id(p) in style_ids).sqrt()
                    terms.append(dict(batch=start//8,samples=len(batch),term=name,value=float(value.detach()),
                                      gradient_norm=float(norm),style_gradient_norm=float(style_norm)))
                positions = model.layout.split(target)[3].detach().cpu().numpy()[:,:,feet]
                for i,pos in enumerate(positions):
                    displacement = np.linalg.norm(np.diff(pos,axis=0),axis=-1)
                    height = pos[1:,:,2]; moving_contact = displacement<=.01
                    contacts.append(dict(**rows[start+i],height_contact_fraction=float((height<.01).mean()),
                                         velocity_contact_fraction=float(moving_contact.mean()),
                                         median_height_m=float(np.median(height)),
                                         contact_height_m=float(np.mean(height[moving_contact])) if moving_contact.any() else None,
                                         noncontact_height_m=float(np.mean(height[~moving_contact])) if (~moving_contact).any() else None))
                    if rows[start+i]['style'] in ('Neutral','Zombie','Chicken','Old'):
                        pictures.append((rows[start+i],height,displacement,moving_contact))
    finally:
        model.train(was_training)
    summary = {}
    for term in sorted({r['term'] for r in terms}):
        selected = [r for r in terms if r['term']==term]
        summary[term] = {k:float(np.average([r[k] for r in selected],weights=[r['samples'] for r in selected]))
                         for k in ('value','gradient_norm','style_gradient_norm')}
    variants = {'control':dict(reconstruction=1.,velocity=.1,consistency=.1,foot=.1),
                'velocity_003':dict(reconstruction=1.,velocity=.03,consistency=.1,foot=.1),
                'contact_001':dict(reconstruction=1.,velocity=.1,consistency=.1,foot_velocity=.01)}
    weighted = {name:{term:{k:weight*v for k,v in summary[term].items()} for term,weight in weights.items()}
                for name,weights in variants.items()}
    report = dict(checkpoint_sha256=digest(checkpoint),data_sha256=digest(data_path),seed=6241,
                  training_examples=rows,raw_batches=terms,terms=summary,weighted_terms=weighted,contacts=contacts,
                  caveat='Norm of each component gradient, before clipping; norms do not sum to the norm of the total gradient. Contact is an ankle-motion heuristic.')
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    (output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,10),layout='constrained')
    for ax,(row,height,displacement,contact) in zip(axes.flat,pictures):
        t=np.arange(len(height))/config.fps
        for foot in range(len(feet)):
            line=ax.plot(t,height[:,foot],label=data['joint_names'][feet[foot]])[0]
            ax.scatter(t[contact[:,foot]],height[contact[:,foot],foot],s=18,color=line.get_color())
        ax.axhline(.01,color='gray',ls='--'); ax.set(title=f'{row["style"]}, frame {row["start"]}',xlabel='Time (s)',ylabel='Ankle height (m)')
    axes.flat[0].legend(); fig.suptitle('Dots: reference displacement <=1 cm/frame; dashed: legacy 1 cm height threshold')
    fig.savefig(output/'contact_masks.png',dpi=150); plt.close(fig)
    print(json.dumps(dict(terms=summary,weighted_terms=weighted,examples=len(rows)),indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cpu'); args=p.parse_args()
    audit(args.checkpoint,args.data,args.output,args.device)


if __name__=='__main__':main()
