"""Paired inference-only ablation of past attention at a 50/50 style blend."""
import argparse
import copy
import csv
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
from .style_blend_persistence import SEEDS, MODES, WINDOWS, window_metrics
from .training_preview import render_comparison

PAST = (-1., -2., -3.)


def continuity(features, positions, call_starts, fps):
    """Kinematic continuity proxies, not physical stability or contact metrics."""
    relative = positions-positions[:, :1]
    step = np.sqrt(np.mean(np.sum(np.diff(relative, axis=0)**2, axis=-1), axis=-1))
    acceleration = np.sqrt(np.mean(np.sum(np.diff(relative, n=2, axis=0)**2, axis=-1), axis=-1))*fps**2
    seams = np.asarray(call_starts, dtype=int)
    # Rollout stores absolute call starts, including any endpoint warmup.
    # Returned features contain only this hold, so index seams locally.
    seams = seams-seams[0]
    seams = seams[(seams >= 2) & (seams < len(positions))]
    return dict(root_relative_accel_rms_m_s2=float(np.sqrt(np.mean(acceleration**2))),
        all_step_p95_cm=float(np.percentile(step,95)*100),
        seam_step_p95_cm=float(np.percentile(step[seams-1],95)*100),
        seam_accel_p95_m_s2=float(np.percentile(acceleration[seams-2],95)),
        root_step_p95_cm=float(np.percentile(np.linalg.norm(np.diff(features[:,:3],axis=0),axis=-1),95)*100))


def run(checkpoint, data_path, baseline_path, output):
    torch.set_num_threads(2)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    baseline=Path(baseline_path)
    previous=json.loads((baseline/'manifest.json').read_text())
    digest=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    assert previous['status']=='complete' and previous['checkpoint_sha256']==digest
    assert previous['seeds']==list(SEEDS) and previous['attention']==[2.,-1.]
    assert previous['command']==[.8,0.,0.] and previous['hold_seconds']==20 and previous['warmup_seconds']==8
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval()
    with open(data_path,'rb') as f:data=pickle.load(f)
    assert saved['joint_names']==data['joint_names'] and saved['parents']==data['parent_indices']
    c,layout=model.config,model.layout
    neutral=select_clip(data,'Neutral','FW');start=len(neutral['global_root_positions'])//2
    initial=motion_features(neutral,saved['parents'],start=start,length=c.past_frames,anchor=c.past_frames-1)
    commands=torch.tensor([.8,0.,0.]).repeat(20*c.fps,1)
    manifest=dict(status='running',checkpoint_sha256=digest,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_manifest_sha256=hashlib.sha256((baseline/'manifest.json').read_bytes()).hexdigest(),baseline_files={},
        past_weights=PAST,style_weight=2.,blend=.5,seeds=SEEDS,hold_seconds=20,warmup_seconds=8,
        command=[.8,0.,0.],protocol='Baseline endpoint warmups shared across attention settings; fixed matched hold noise. Baseline -1 results reused exactly from verified prior experiment.',references=previous['references'])
    rows=[];gaps=[];continuity_rows=[]
    with torch.inference_mode():
        for suffix in ('FW','SW','TR1'):
            directory=out/suffix;directory.mkdir();refs=[]
            for style in ('Aeroplane','Dinosaur'):
                m=select_clip(data,style,suffix);s=(len(m['global_root_positions'])-c.style_max)//2
                entry=next(x for x in previous['references'] if x['case']==suffix and x['style']==style)
                assert (entry['filename'],entry['start'],entry['length'])==(m['filename'],s,c.style_max)
                refs.append(motion_features(m,saved['parents'],start=s,length=c.style_max))
            la,lb=[model.encode_style(r[None]) for r in refs];latent=slerp(la,lb,.5)
            pictures={}
            for seed in SEEDS:
                warm={'Neutral':{}};endpoints={}
                for mode,z in zip(MODES[1:],(la,lb)):
                    torch.manual_seed(seed+1000);state={}
                    result=rollout(model,diffusion,initial,refs[0],commands[:8*c.fps],latent_schedule=lambda _:z,state=state)
                    warm[mode]=state
                    _,local,_=posture(result['features'],layout,saved['joint_names'])
                    endpoints[mode]=local[-3*c.fps:].mean(0)
                origin=endpoints[MODES[1]];axis=endpoints[MODES[2]]-origin;denom=float((axis*axis).sum())
                for past in PAST:
                    means={}
                    for mode in MODES:
                        stem=f'seed{seed}_past{past:g}_{mode}'
                        if past==-1:
                            source=baseline/suffix/f'seed{seed}_B0.50_{mode}.npz'
                            manifest['baseline_files'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                            with np.load(source,allow_pickle=False) as d:
                                np.testing.assert_allclose(d['latent'],latent.numpy(),atol=1e-6)
                                assert d['features'].shape==(600,layout.dim)
                                result={k:torch.from_numpy(d[k].copy()) for k in ['features','command_trajectory','condition_call_start']}
                        else:
                            torch.manual_seed(seed)
                            result=rollout(model,diffusion,initial,refs[0],commands,latent_schedule=lambda _:latent,
                                past_weight=past,state=copy.deepcopy(warm[mode]))
                            np.savez_compressed(directory/(stem+'.npz'),**{k:v.numpy() for k,v in result.items()},
                                latent=latent.numpy(),parents=saved['parents'],past_weight=past,seed=seed)
                        assert torch.isfinite(result['features']).all()
                        pos,local,metrics=posture(result['features'],layout,saved['joint_names'])
                        metrics['command_position_error_cm']=(result['features'][:,:2]-result['command_trajectory'][:,:2]).norm(dim=-1).numpy()*100
                        save_csv(directory/(stem+'.csv'),[dict(frame=j,seconds=j/c.fps,**{k:float(v[j]) for k,v in metrics.items()}) for j in range(len(pos))])
                        means[mode]={w:local[a*c.fps:b*c.fps].mean(0) for w,(a,b) in WINDOWS.items()}
                        for window,values in window_metrics(metrics,c.fps).items():
                            pose=means[mode][window]
                            rows.append(dict(case=suffix,seed=seed,past_weight=past,mode=mode,window=window,
                                endpoint_projection=float(((pose-origin)*axis).sum()/denom) if denom>1e-10 else None,**values))
                        continuity_rows.append(dict(case=suffix,seed=seed,past_weight=past,mode=mode,
                            **continuity(result['features'].numpy(),pos,result['condition_call_start'].numpy(),c.fps)))
                        if seed==SEEDS[0]:
                            for window in ('early','late'):
                                a,b=WINDOWS[window];pictures[past,mode,window]=pos[a*c.fps:b*c.fps]
                    for window in WINDOWS:
                        gap=np.linalg.norm(means[MODES[1]][window]-means[MODES[2]][window],axis=-1).mean()*100
                        gaps.append(dict(case=suffix,seed=seed,past_weight=past,window=window,mean_pose_gap_cm=float(gap)))
                    save_csv(out/'summary.csv',rows);save_csv(out/'history_gaps.csv',gaps);save_csv(out/'continuity.csv',continuity_rows)
                    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
                    print(f'{suffix} seed={seed} past={past:g}: complete',flush=True)
            for window in ('early','late'):
                render_comparison([[pictures[past,mode,window] for mode in MODES] for past in PAST],
                    [[f'past {past:g}: {mode}' for mode in MODES] for past in PAST],saved['parents'],
                    directory/f'comparison_{window}.gif',c.fps,
                    f'{suffix} 50/50 | seed {SEEDS[0]} | {window} {WINDOWS[window][0]}–{WINDOWS[window][1]}s | rows: past attention')
            make_plot(directory,rows,gaps,continuity_rows,suffix)
    manifest['status']='complete';(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Complete:',out,flush=True)


def make_plot(directory,rows,gaps,quality,case):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,7));FigureCanvasAgg(fig)
    specifications=[('Late history gap (cm)',gaps,'mean_pose_gap_cm',True),
        ('Late command error (cm)',rows,'command_position_error_cm',True),
        ('Root-relative acceleration RMS (m/s²)',quality,'root_relative_accel_rms_m_s2',False),
        ('Seam step p95 (cm)',quality,'seam_step_p95_cm',False)]
    for i,(title,source,key,late) in enumerate(specifications):
        ax=fig.add_subplot(2,2,i+1)
        for seed in SEEDS:
            vals=[]
            for past in PAST:
                selected=[r[key] for r in source if r['case']==case and r['seed']==seed and r['past_weight']==past
                          and (not late or r['window']=='late')]
                vals.append(np.mean(selected))
            ax.plot(PAST,vals,marker='o',label=str(seed))
        ax.set_title(title);ax.set_xlabel('Past attention bias (more negative = weaker)');ax.grid(alpha=.2)
    fig.axes[0].legend(title='Seed');fig.suptitle(f'{case}: paired history-attention diagnosis; continuity averaged over starting histories')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(directory/'diagnostics.png');fig.clear()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data','baseline','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();run(a.checkpoint,a.data,a.baseline,a.output)


if __name__=='__main__':main()
