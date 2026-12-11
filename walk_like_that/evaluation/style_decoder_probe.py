"""Separate fixed-input denoiser, diffusion-chain and autoregressive blend response."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from ..demo import motion_features
from ..train_diffusion import load_checkpoint
from ..data.motion_repr import heading, transform_motion
from ..inference.rollout import rollout, command_trajectory
from ..inference.style_interpolation import slerp
from .style_blend_sweep import select_clip, posture, save_csv
from .style_blend_persistence import SEEDS
from .training_preview import render_comparison

WEIGHTS = tuple(i/20 for i in range(21))
ROLLOUT_WEIGHTS = (0., .25, .4, .45, .5, .55, .6, .75, 1.)


def input_digest(*tensors):
    h=hashlib.sha256()
    for t in tensors:h.update(t.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(checkpoint, data_path, output):
    torch.set_num_threads(2)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval()
    with open(data_path,'rb') as f:data=pickle.load(f)
    assert saved['joint_names']==data['joint_names'] and saved['parents']==data['parent_indices']
    c,layout=model.config,model.layout
    motion=select_clip(data,'Neutral','FW');start=len(motion['global_root_positions'])//2
    content=motion_features(motion,saved['parents'],start=start,length=c.past_frames+c.future_frames,anchor=c.past_frames-1)
    seed_motion=content[:c.past_frames]
    yaw=heading(layout.split(seed_motion[-1])[1]);origin=seed_motion[-1,:3].clone();origin[2]=0
    history=transform_motion(seed_motion,layout,origin,yaw,inverse=True)[None]
    clean=transform_motion(content[c.past_frames:],layout,origin,yaw,inverse=True)[None]/model.scale
    commands=torch.tensor([.8,0.,0.]).repeat(4*c.fps,1)
    trajectory=command_trajectory(commands[:c.future_frames],c.fps)[None]
    manifest=dict(status='running',checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=SEEDS,probe_weights=WEIGHTS,
        rollout_weights=ROLLOUT_WEIGHTS,timesteps=[0,c.diffusion_steps//2-1,c.diffusion_steps-1],
        attention=[2.,-1.],history=dict(filename=motion['filename'],start=start,length=c.past_frames),
        command=[.8,0.,0.],fixed_inputs={},references=[],
        caveat='One-step q_sample uses a fixed recorded Neutral future as clean anchor. At low noise this input already specifies Neutral-like motion; no reconstruction accuracy comparison is made. Full diffusion starts from fixed pure noise. Rollout conditions/history evolve after initial call.')
    rows=[];checks=[]
    with torch.inference_mode():
        for case in ('FW','SW','TR1'):
            directory=out/case;directory.mkdir();refs=[]
            for style in ('Aeroplane','Dinosaur'):
                m=select_clip(data,style,case);s=(len(m['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(m,saved['parents'],start=s,length=c.style_max))
                manifest['references'].append(dict(case=case,style=style,filename=m['filename'],start=s,length=c.style_max))
            a,b=[model.encode_style(r[None]) for r in refs];latents=torch.cat([slerp(a,b,w) for w in WEIGHTS])
            animation={}
            for seed in SEEDS:
                torch.manual_seed(seed);noise=torch.randn_like(clean)
                inputs=dict(history=history.numpy(),trajectory=trajectory.numpy(),clean_anchor=clean.numpy(),noise=noise.numpy(),latents=latents.numpy(),weights=np.array(WEIGHTS))
                for t in manifest['timesteps']:
                    times=torch.tensor([t]);noisy=diffusion.q_sample(clean,times,noise)
                    inputs[f'noisy_t{t}']=noisy.numpy()
                    digest=input_digest(noisy,history,trajectory,times)
                    manifest['fixed_inputs'][f'{case}_{seed}_t{t}']=digest
                    predictions=[]
                    for i,w in enumerate(WEIGHTS):
                        pred=model(noisy,times,history,trajectory,latent=latents[i:i+1],style_weight=2.,past_weight=-1.)*model.scale
                        assert input_digest(noisy,history,trajectory,times)==digest
                        predictions.append(pred[0].numpy())
                        append_metrics(rows,case,seed,f'denoiser_t{t}',w,pred[0],layout,saved['joint_names'])
                    np.savez_compressed(directory/f'seed{seed}_denoiser_t{t}.npz',features=np.array(predictions),weights=WEIGHTS)
                chain=[]
                for i,w in enumerate(WEIGHTS):
                    # Repeat the initial-noise draw so posterior RNG aligns with rollout.
                    torch.manual_seed(seed);sample_noise=torch.randn_like(clean)
                    assert torch.equal(sample_noise,noise)
                    pred=diffusion.sample(model,history,trajectory,latents[i:i+1],noise=sample_noise)[0]
                    chain.append(pred.numpy());append_metrics(rows,case,seed,'diffusion_chain',w,pred,layout,saved['joint_names'])
                np.savez_compressed(directory/f'seed{seed}_diffusion_chain.npz',features=np.array(chain),weights=WEIGHTS)
                np.savez_compressed(directory/f'seed{seed}_fixed_inputs.npz',**inputs)
                for w in ROLLOUT_WEIGHTS:
                    z=slerp(a,b,w);torch.manual_seed(seed)
                    result=rollout(model,diffusion,seed_motion,refs[0],commands,latent_schedule=lambda _:z)
                    assert torch.isfinite(result['features']).all()
                    np.savez_compressed(directory/f'seed{seed}_rollout_B{w:.2f}.npz',**{k:v.numpy() for k,v in result.items()},latent=z.numpy(),weight=w)
                    append_metrics(rows,case,seed,'rollout_late',w,result['features'][c.fps:],layout,saved['joint_names'])
                    append_metrics(rows,case,seed,'rollout_initial',w,result['features'][:c.future_frames-c.overlap],layout,saved['joint_names'])
                    # Initial committed chunk must match fixed-history complete sampling.
                    index=WEIGHTS.index(w);n=c.future_frames-c.overlap
                    expected=transform_motion(torch.from_numpy(chain[index][:n]),layout,origin,yaw)
                    residual=float((result['features'][:n]-expected).abs().max())
                    checks.append(dict(case=case,seed=seed,weight=w,first_chunk_max_feature_difference=residual))
                    if residual>1e-4:raise ValueError(f'First-call conditions differ: {residual}')
                    if seed==SEEDS[0]:animation[w]=layout.split(result['features'])[3].numpy()
                save_csv(out/'summary.csv',rows);save_csv(out/'first_chunk_checks.csv',checks)
                (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
                print(case,seed,'fixed probes, chain and rollouts complete',flush=True)
            render_comparison([[animation[w] for w in ROLLOUT_WEIGHTS[j:j+3]] for j in (0,3,6)],
                [[f'Dinosaur {w:.0%}' for w in ROLLOUT_WEIGHTS[j:j+3]] for j in (0,3,6)],saved['parents'],
                directory/'rollout_grid.gif',c.fps,f'{case}: fixed Neutral start, seed {SEEDS[0]}, 0.8 m/s')
            make_plot(directory,rows,case)
    manifest['status']='complete';(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Complete:',out,flush=True)


def append_metrics(rows,case,seed,stage,weight,features,layout,names):
    if not torch.isfinite(features).all():raise ValueError('Nonfinite probe')
    _,local,metrics=posture(features,layout,names)
    rows.append(dict(case=case,seed=seed,stage=stage,weight=weight,
        **{k:float(v.mean()) for k,v in metrics.items()}))


def make_plot(directory,rows,case):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,8));FigureCanvasAgg(fig)
    stages=['denoiser_t0','denoiser_t3','denoiser_t7','diffusion_chain','rollout_initial','rollout_late']
    for n,key in enumerate(['wrist_separation_m','knee_flexion_deg','pelvis_height_m','torso_forward_lean_deg']):
        ax=fig.add_subplot(2,2,n+1)
        for stage in stages:
            weights=sorted({r['weight'] for r in rows if r['case']==case and r['stage']==stage})
            values=[[r[key] for r in rows if r['case']==case and r['stage']==stage and r['weight']==w] for w in weights]
            mean=np.mean(values,axis=1);lo=np.min(values,axis=1);hi=np.max(values,axis=1)
            line,=ax.plot(weights,mean,label=stage,marker='.',markersize=3)
            ax.fill_between(weights,lo,hi,color=line.get_color(),alpha=.08)
        ax.set_title(key.replace('_',' '));ax.set_xlabel('Dinosaur blend weight');ax.grid(alpha=.2)
    fig.axes[0].legend(fontsize=8);fig.suptitle(f'{case}: fixed-input denoiser vs diffusion vs autoregression | mean/range across 3 seeds')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(directory/'response_curves.png');fig.clear()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();run(a.checkpoint,a.data,a.output)


if __name__=='__main__':main()
