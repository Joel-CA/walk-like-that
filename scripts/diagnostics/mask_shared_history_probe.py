"""Shared parent-history causal replay across masking pilot checkpoints (CPU)."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from walk_like_that.demo import motion_features
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.inference.rollout import rollout
from walk_like_that.inference.style_interpolation import slerp
from walk_like_that.evaluation.style_history_replay import replay
from walk_like_that.evaluation.style_blend_sweep import select_clip, posture, save_csv
from walk_like_that.evaluation.training_preview import render_comparison

ROOT = Path('runs/history_mask_pilot_v1_20261110')
OUT = ROOT/'shared_history'
TRACE = Path('runs/joint_history_replay_20261109')
WEIGHTS = (0., .5, .55, .6, .65, .7, 1.)
SEEDS = (2026,2027,2028)
CASES = ('FW','SW','TR1')
NAMES = ['baseline_epoch0100']+[f'seed{s}_mask{m}' for s in (4021,4022) for m in ('015','030')]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=False)
    expected=json.loads((ROOT/'comparison/analysis.json').read_text())['results']
    manifest=dict(status='running',weights=WEIGHTS,seeds=SEEDS,cases=CASES,call=6,
        histories=['initial_neutral','parent_B0.55','parent_B0.85'],attention=[2.,-1.],
        source_sha256=sha(Path(__file__)),checkpoints={},trace_sha256={},references=[],
        scope='Aeroplane/Dinosaur centered FW/SW/TR1 references; shared parent call6 trajectory and complete CPU RNG. Each checkpoint encodes identical raw references with its own encoder. No training or model default changes.')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with open('data/100style.pkl','rb') as f:data=pickle.load(f)
    manifest['data_sha256']=sha(Path('data/100style.pkl'))
    rows=[];checks=[];summary={};animations={}
    with torch.inference_mode():
        for name in NAMES:
            checkpoint=Path('runs/joint_final_20261109/checkpoints/epoch_0100.pt') if name==NAMES[0] else ROOT/'outputs'/name/'pilot.pt'
            assert sha(checkpoint)==expected[name]['checkpoint_sha256']
            manifest['checkpoints'][name]=sha(checkpoint)
            model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval()
            assert saved['parents']==data['parent_indices'] and saved['joint_names']==data['joint_names']
            c=model.config
            neutral=select_clip(data,'Neutral','FW')
            initial=motion_features(neutral,saved['parents'],start=len(neutral['global_root_positions'])//2,length=c.past_frames,anchor=c.past_frames-1)
            commands=torch.tensor([.8,0.,0.]).repeat(4*c.fps,1)
            summary[name]={}
            for case in CASES:
                refs=[]
                for style in ('Aeroplane','Dinosaur'):
                    clip=select_clip(data,style,case);start=(len(clip['global_root_positions'])-c.style_max)//2
                    refs.append(motion_features(clip,saved['parents'],start=start,length=c.style_max))
                    if name==NAMES[0]:manifest['references'].append(dict(case=case,filename=clip['filename'],start=start,length=c.style_max))
                a,b=[model.encode_style(r[None]) for r in refs]
                latents=[slerp(a,b,w) for w in WEIGHTS]
                assert all(torch.allclose(z.norm(dim=-1),torch.ones(1),atol=1e-5) for z in latents)
                measurements={}
                for seed in SEEDS:
                    paths=[TRACE/case/f'seed{seed}_B{w:.2f}_correction1.npz' for w in (.55,.6,.85)]
                    traces=[]
                    for p in paths:
                        manifest['trace_sha256'][str(p)]=sha(p)
                        with np.load(p) as d:traces.append({k:torch.from_numpy(d[k].copy()) for k in ('history','trajectory','latent','rng_before','rng_after','prediction')})
                    central=traces[1]
                    record={k:v[6] for k,v in central.items()};record.update(style_weight=2.,past_weight=-1.)
                    histories=[central['history'][0],traces[0]['history'][6],traces[2]['history'][6]]
                    if name==NAMES[0]:
                        pred=replay(model,diffusion,record,central['history'][6],record['latent'])
                        error=float((pred-record['prediction']).abs().max());assert error<1e-6
                        checks.append(dict(case=case,seed=seed,exact_parent_replay_error=error))
                    for mode,history in zip(manifest['histories'],histories):
                        features=[]
                        for w,z in zip(WEIGHTS,latents):
                            pred=replay(model,diffusion,record,history,z)[0];features.append(pred.numpy())
                            add(rows,measurements,name,case,seed,mode,w,pred,model,saved)
                        np.savez_compressed(OUT/f'{name}_{case}_{seed}_{mode}.npz',features=np.array(features),weights=WEIGHTS,history=history.numpy(),trajectory=record['trajectory'].numpy(),rng_before=record['rng_before'].numpy(),latents=torch.cat(latents).numpy())
                    features=[]
                    for w,z in zip(WEIGHTS,latents):
                        torch.manual_seed(seed)
                        result=rollout(model,diffusion,initial,refs[0],commands,latent_schedule=lambda _:z)
                        pred=result['features'];features.append(pred.numpy())
                        add(rows,measurements,name,case,seed,'autoregressive',w,pred[-2*c.fps:],model,saved)
                        if seed==SEEDS[0] and w in (.5,.6,.7):animations[name,case,w]=model.layout.split(pred)[3].numpy()
                    np.savez_compressed(OUT/f'{name}_{case}_{seed}_autoregressive.npz',features=np.array(features),weights=WEIGHTS)
                summary[name][case]={}
                for mode in manifest['histories']+['autoregressive']:
                    curves=[];slopes=[];responses=[];spans=[]
                    for seed in SEEDS:
                        poses=np.array([measurements[seed,mode,w][0] for w in WEIGHTS]);axis=poses[-1]-poses[0];denom=float((axis*axis).sum());assert denom>1e-8
                        curve=((poses-poses[0])*axis).sum(axis=(1,2))/denom
                        curves.append(curve.tolist());slopes.append(float(np.max(np.abs(np.diff(curve)/np.diff(WEIGHTS)))))
                        # Absolute whole-joint trajectory response across .5 -> .7; same horizon within each mode.
                        lo,hi=[measurements[seed,mode,w][1] for w in (.5,.7)]
                        responses.append(float(np.linalg.norm(hi-lo,axis=-1).mean()*100))
                        spans.append(float(np.linalg.norm(axis,axis=-1).mean()*100))
                    summary[name][case][mode]=dict(curves=curves,mean_max_slope=float(np.mean(slopes)),response_50_to_70_cm=float(np.mean(responses)),endpoint_span_cm=float(np.mean(spans)))
                save_csv(OUT/'metrics.csv',rows)
                (OUT/'analysis.json').write_text(json.dumps(summary,indent=2))
                print(name,case,'complete',flush=True)
    save_csv(OUT/'checks.csv',checks)
    fig=Figure(figsize=(16,11));FigureCanvasAgg(fig)
    for i,mode in enumerate(manifest['histories']+['autoregressive']):
        for j,case in enumerate(CASES):
            ax=fig.add_subplot(4,3,i*3+j+1)
            for name in NAMES:
                p=summary[name][case][mode];ax.plot(WEIGHTS,np.mean(p['curves'],axis=0),'.-',label=name)
            ax.set(title=f'{case}: {mode}',xlabel='Dinosaur latent weight',ylabel='Endpoint pose projection');ax.grid(alpha=.2)
    fig.axes[0].legend(fontsize=6);fig.tight_layout();fig.savefig(OUT/'curves.png',dpi=130)
    for case in CASES:
        render_comparison([[animations[n,case,w][-60:] for w in (.5,.6,.7)] for n in NAMES],
            [[f'{n} / B{w:.0%}' for w in (.5,.6,.7)] for n in NAMES],saved['parents'],OUT/f'{case}.gif',c.fps,f'{case}: parent and paired pilots; last 2s, seed2026')
    manifest.update(status='complete',metric_rows=len(rows),exact_parent_replays=len(checks))
    manifest['archive_sha256']={p.name:sha(p) for p in OUT.glob('*.npz')}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def add(rows,measurements,name,case,seed,mode,w,pred,model,saved):
    assert torch.isfinite(pred).all()
    _,local,metrics=posture(pred,model.layout,saved['joint_names'])
    measurements[seed,mode,w]=(local.mean(0),local)
    rows.append(dict(checkpoint=name,case=case,seed=seed,mode=mode,weight=w,**{k:float(v.mean()) for k,v in metrics.items()}))

if __name__=='__main__':main()
