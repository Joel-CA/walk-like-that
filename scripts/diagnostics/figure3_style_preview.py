"""Declared Figure-3-style kinematic preview; author window/weights are unknown."""
import json
import hashlib
import pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.demo import motion_features
from walk_like_that.inference.streaming import StreamingRollout
from walk_like_that.inference.rollout import rollout
from walk_like_that.inference.style_interpolation import slerp
from walk_like_that.evaluation.style_blend_sweep import select_clip,posture,save_csv
from walk_like_that.evaluation.training_preview import render_comparison

OUT=Path('runs/figure3_style_preview_20261110')
WEIGHTS=[0.,.25,.5,.75,1.]
SCHEDULE=WEIGHTS+WEIGHTS[-2::-1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=False)
    checkpoint='runs/joint_final_20261109/checkpoints/epoch_0100.pt'
    assert sha(checkpoint)=='3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47'
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval();c=model.config
    with open('data/100style.pkl','rb') as f:data=pickle.load(f)
    neutral=select_clip(data,'Neutral','FW')
    start=len(neutral['global_root_positions'])//2
    initial=motion_features(neutral,saved['parents'],start=start,length=c.past_frames,anchor=c.past_frames-1)
    command=torch.tensor([.8,0.,0.]);rows=[];checks=[];manifest=dict(status='running',checkpoint_sha256=sha(checkpoint),data_sha256=sha('data/100style.pkl'),weights=WEIGHTS,continuous_schedule=SCHEDULE,seconds_per_weight=4,seeds=[2026,2027,2028],references=[],initial_history=dict(filename=neutral['filename'],start=start),command=command.tolist(),source_sha256={p:sha(p) for p in ('scripts/diagnostics/figure3_style_preview.py','walk_like_that/inference/streaming.py')},scope='Parent kinematic approximation, not exact author demo; centered FW150-frame references; independent Neutral starts vs ascending/descending continuous history. Style changes at nominal sampling calls.')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with torch.inference_mode():
        for other in ('Dinosaur','FlickLegs'):
            case='Aeroplane_'+other;refs=[];pictures={}
            for style in ('Aeroplane',other):
                m=select_clip(data,style,'FW');s=(len(m['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(m,saved['parents'],start=s,length=c.style_max))
                manifest['references'].append(dict(case=case,style=style,filename=m['filename'],start=s,length=c.style_max))
            a,b=[model.encode_style(r[None]) for r in refs];zs={w:slerp(a,b,w) for w in WEIGHTS}
            np.savez_compressed(OUT/f'{case}_references.npz',features=torch.stack(refs).numpy(),latents=torch.cat([a,b]).numpy())
            for seed in manifest['seeds']:
                for w in WEIGHTS:
                    torch.manual_seed(seed);stream=StreamingRollout(model,diffusion,initial)
                    features=torch.stack([stream.step(command,zs[w],w) for _ in range(120)])
                    assert stream.call_starts==[0,17,34,51,68,85,102,119]
                    if seed==2026:
                        torch.manual_seed(seed);baseline=rollout(model,diffusion,initial,refs[0],command.repeat(120,1),latent_schedule=lambda _:zs[w])
                        assert torch.equal(features,baseline['features']);checks.append(dict(case=case,weight=w,offline_feature_error=0.))
                        pictures['independent',w]=model.layout.split(features[-60:])[3].numpy()
                    save(OUT/f'{case}_{seed}_independent_B{w:.2f}.npz',features,stream.call_starts)
                    metric(rows,case,seed,'independent',w,features,model,saved)
                torch.manual_seed(seed);stream=StreamingRollout(model,diffusion,initial);parts=[];active=[]
                for stage,w in enumerate(SCHEDULE):
                    frames=[]
                    for _ in range(120):
                        frames.append(stream.step(command,zs[w],w));active.append(stream.active_tag)
                    features=torch.stack(frames);parts.append(features)
                    mode='ascending' if stage<=4 else 'descending'
                    metric(rows,case,seed,mode,w,features,model,saved)
                    if seed==2026:pictures[mode,w]=model.layout.split(features[-60:])[3].numpy()
                assert stream.call_starts==list(range(0,1080,17))
                save(OUT/f'{case}_{seed}_continuous.npz',torch.cat(parts),stream.call_starts,active=np.array(active),requested=np.repeat(SCHEDULE,120))
                print(case,seed,'complete',flush=True)
            # The shared 100% turning point belongs to both directional views.
            pictures['descending',1.]=pictures['ascending',1.]
            render_comparison([[pictures[mode,w] for w in WEIGHTS] for mode in ('independent','ascending','descending')],
                [[f'{mode}: B {w:.0%}' for w in WEIGHTS] for mode in ('independent','ascending','descending')],saved['parents'],OUT/f'{case}.gif',c.fps,f'{case}: parent checkpoint | last2s of each4s hold | seed2026')
            render_comparison([[model.layout.split(r)[3].numpy() for r in refs]],[['Aeroplane reference',f'{other} reference']],saved['parents'],OUT/f'{case}_references.gif',c.fps,'Exact centered reference windows (5 seconds)')
            save_csv(OUT/'metrics.csv',rows)
    for p in OUT.glob('*.npz'):
        with np.load(p) as d:assert all(np.isfinite(d[k]).all() for k in d.files)
    for p in OUT.glob('*.gif'):
        with Image.open(p) as im:
            for i in range(im.n_frames):im.seek(i);im.load()
    manifest.update(status='complete',offline_checks=checks,archive_sha256={p.name:sha(p) for p in OUT.glob('*.npz')})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    html=['<!doctype html><meta charset="utf-8"><title>Figure3-style parent preview</title><style>body{font:16px sans-serif;max-width:1450px;margin:30px auto}img{max-width:100%}</style><h1>Parent checkpoint: published style pairs</h1><p>Declared approximation, not exact author settings. Columns0/25/50/75/100% styleB. Rows independent Neutral starts, continuous ascending history, then descending history (columns arranged by weight, not playback order). Last2seconds of each4-second hold; seed2026. Descending100% reuses the ascending turning point. All source features and three seeds saved. Normal cadence17frames; style-only changes apply at the next call, with up to16frames delay. Kinematic output only.</p>']
    for case in ('Aeroplane_Dinosaur','Aeroplane_FlickLegs'):html += [f'<h2>{case}</h2>',f'<img src="{case}_references.gif">',f'<img src="{case}.gif">']
    (OUT/'index.html').write_text('\n'.join(html))
    print('Verified',len(manifest['archive_sha256']),'archives and',len(checks),'exact offline controls',flush=True)


def save(path,features,calls,**extra):
    assert torch.isfinite(features).all()
    np.savez_compressed(path,features=features.numpy(),call_starts=calls,**extra)


def metric(rows,case,seed,mode,w,features,model,saved):
    _,_,values=posture(features[-60:],model.layout,saved['joint_names'])
    rows.append(dict(case=case,seed=seed,mode=mode,weight=w,**{k:float(v.mean()) for k,v in values.items()}))

if __name__=='__main__':main()
