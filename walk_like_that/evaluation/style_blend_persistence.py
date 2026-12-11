"""Long-hold, multi-seed test of style blend history dependence."""
import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from ..demo import motion_features
from ..train_diffusion import load_checkpoint
from ..inference.rollout import rollout
from ..inference.style_interpolation import slerp
from .style_blend_sweep import select_clip, posture, save_csv
from .training_preview import render_comparison

WEIGHTS = (.4, .5, .6)
SEEDS = (2026, 2027, 2028)
MODES = ('Neutral', 'from_Aeroplane', 'from_Dinosaur')
WINDOWS = {'early': (1, 4), 'middle': (7, 10), 'late': (17, 20)}


def window_metrics(metrics, fps):
    return {window: {key: float(values[start*fps:end*fps].mean()) for key, values in metrics.items()}
            for window, (start, end) in WINDOWS.items()}


def run(checkpoint, data_path, output):
    torch.set_num_threads(2)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval()
    with open(data_path,'rb') as f:data=pickle.load(f)
    assert data['joint_names']==saved['joint_names'] and data['parent_indices']==saved['parents']
    c,layout=model.config,model.layout
    neutral=select_clip(data,'Neutral','FW');start=len(neutral['global_root_positions'])//2
    initial=motion_features(neutral,saved['parents'],start=start,length=c.past_frames,anchor=c.past_frames-1)
    commands=torch.tensor([.8,0.,0.]).repeat(20*c.fps,1)
    manifest=dict(status='running',checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        weights=WEIGHTS,seeds=SEEDS,modes=MODES,windows_seconds=WINDOWS,hold_seconds=20,warmup_seconds=8,
        command=[.8,0.,0.],attention=[2.,-1.],fps=c.fps,
        neutral_history=dict(filename=neutral['filename'],start=start,length=c.past_frames),
        protocol='Direct switch to blend after endpoint warmup, not a gradual slider sweep. Matched hold noise across histories and weights for each seed.',references=[])
    rows=[];gaps=[]
    with torch.inference_mode():
        for suffix in ('FW','SW','TR1'):
            directory=out/suffix;directory.mkdir()
            refs=[]
            for style in ('Aeroplane','Dinosaur'):
                m=select_clip(data,style,suffix);s=(len(m['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(m,saved['parents'],start=s,length=c.style_max))
                manifest['references'].append(dict(case=suffix,style=style,filename=m['filename'],start=s,length=c.style_max))
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
            la,lb=[model.encode_style(r[None]) for r in refs]
            gif_clips={}
            for seed in SEEDS:
                warm={'Neutral':{}}
                for mode,latent in zip(MODES[1:],(la,lb)):
                    torch.manual_seed(seed+1000);state={}
                    rollout(model,diffusion,initial,refs[0],commands[:8*c.fps],latent_schedule=lambda _:latent,state=state)
                    warm[mode]=state
                for weight in WEIGHTS:
                    local_means={}
                    latent=slerp(la,lb,weight)
                    for mode in MODES:
                        torch.manual_seed(seed)
                        result=rollout(model,diffusion,initial,refs[0],commands,
                            latent_schedule=lambda _:latent,state=copy.deepcopy(warm[mode]))
                        assert torch.isfinite(result['features']).all()
                        pos,local,metrics=posture(result['features'],layout,saved['joint_names'])
                        metrics['command_position_error_cm']=(result['features'][:,:2]-result['command_trajectory'][:,:2]).norm(dim=-1).numpy()*100
                        stem=f'seed{seed}_B{weight:.2f}_{mode}'
                        np.savez_compressed(directory/(stem+'.npz'),**{k:v.numpy() for k,v in result.items()},
                            local_positions=local,latent=latent.numpy(),weight=weight,seed=seed,parents=saved['parents'])
                        save_csv(directory/(stem+'.csv'),[dict(frame=j,seconds=j/c.fps,**{k:float(v[j]) for k,v in metrics.items()}) for j in range(len(pos))])
                        for window,values in window_metrics(metrics,c.fps).items():
                            rows.append(dict(case=suffix,seed=seed,weight=weight,mode=mode,window=window,**values))
                        local_means[mode]={w:local[a*c.fps:b*c.fps].mean(0) for w,(a,b) in WINDOWS.items()}
                        if weight==.5:
                            for w in ('early','late'):
                                a,b=WINDOWS[w];gif_clips[seed,mode,w]=pos[a*c.fps:b*c.fps]
                    for window in WINDOWS:
                        gap=np.linalg.norm(local_means[MODES[1]][window]-local_means[MODES[2]][window],axis=-1).mean()
                        gaps.append(dict(case=suffix,seed=seed,weight=weight,window=window,mean_pose_gap_cm=float(gap*100)))
                    save_csv(out/'summary.csv',rows);save_csv(out/'history_gaps.csv',gaps)
                    print(f'{suffix} seed={seed} B={weight:.2f}: three histories complete',flush=True)
            print('Rendering',suffix,flush=True)
            for window in ('early','late'):
                render_comparison([[gif_clips[seed,mode,window] for mode in MODES] for seed in SEEDS],
                    [[f'{mode} | seed {seed}' for mode in MODES] for seed in SEEDS],saved['parents'],
                    directory/f'B50_{window}.gif',c.fps,
                    f'Aeroplane/Dinosaur {suffix} 50/50 | {window}: {WINDOWS[window][0]}–{WINDOWS[window][1]}s after switch')
            plot_case(directory,[r for r in rows if r['case']==suffix],[r for r in gaps if r['case']==suffix])
    manifest['status']='complete';(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Complete:',out,flush=True)


def plot_case(directory, rows, gaps):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,8));FigureCanvasAgg(fig)
    for column,weight in enumerate(WEIGHTS):
        ax=fig.add_subplot(2,3,column+1)
        for seed in SEEDS:
            r=[next(x for x in gaps if x['weight']==weight and x['seed']==seed and x['window']==w) for w in WINDOWS]
            ax.plot([2.5,8.5,18.5],[x['mean_pose_gap_cm'] for x in r],marker='o',label=str(seed))
        ax.set_title(f'Dinosaur {weight:.0%}: history gap');ax.set_ylabel('Mean-pose joint distance (cm)');ax.set_xlabel('Window midpoint (s)');ax.grid(alpha=.2)
        ax=fig.add_subplot(2,3,column+4)
        for mode in MODES:
            group=[[r['wrist_separation_m'] for r in rows if r['weight']==weight and r['mode']==mode and r['window']==w] for w in WINDOWS]
            avg=np.mean(group,axis=1);lo=np.min(group,axis=1);hi=np.max(group,axis=1)
            ax.plot([2.5,8.5,18.5],avg,marker='o',label=mode);ax.fill_between([2.5,8.5,18.5],lo,hi,alpha=.15)
        ax.set_title('Wrist separation: mean and seed range');ax.set_ylabel('Metres');ax.set_xlabel('Window midpoint (s)');ax.grid(alpha=.2)
    fig.axes[0].legend(title='Noise seed');fig.axes[1].legend(fontsize=8)
    fig.suptitle(f'{directory.name}: 20-second blend holds, 8-second endpoint warmups; ranges are not confidence intervals')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(directory/'diagnostics.png');fig.clear()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.checkpoint,a.data,a.output)


if __name__=='__main__':main()
