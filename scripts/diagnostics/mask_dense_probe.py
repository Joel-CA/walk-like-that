"""Dense continuation of the shared-history probe; reuse hash-checked old samples."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from walk_like_that.demo import motion_features
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.inference.rollout import rollout
from walk_like_that.inference.style_interpolation import slerp
from walk_like_that.evaluation.style_history_replay import replay
from walk_like_that.evaluation.style_blend_sweep import select_clip,posture
from walk_like_that.evaluation.style_transition_width import transition_metrics

ROOT=Path('runs/history_mask_pilot_v1_20261110')
OLD=ROOT/'shared_history'
OUT=ROOT/'dense_history'
WEIGHTS=[0.]+[i/1000 for i in range(400,901,25)]+[1.]
NAMES=['baseline_epoch0100']+[f'seed{s}_mask{m}' for s in (4021,4022) for m in ('015','030')]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(name):
    torch.set_num_threads(2)
    out=OUT/name;out.mkdir(parents=True,exist_ok=False)
    old=json.loads((OLD/'manifest.json').read_text());assert old['status']=='complete'
    checkpoint=Path('runs/joint_final_20261109/checkpoints/epoch_0100.pt') if name==NAMES[0] else ROOT/'outputs'/name/'pilot.pt'
    assert sha(checkpoint)==old['checkpoints'][name]
    assert sha(Path('data/100style.pkl'))==old['data_sha256']
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval();c=model.config
    with open('data/100style.pkl','rb') as f:data=pickle.load(f)
    neutral=select_clip(data,'Neutral','FW')
    initial=motion_features(neutral,saved['parents'],start=len(neutral['global_root_positions'])//2,length=c.past_frames,anchor=c.past_frames-1)
    commands=torch.tensor([.8,0.,0.]).repeat(4*c.fps,1)
    manifest=dict(status='running',checkpoint_sha256=sha(checkpoint),source_sha256=sha(Path(__file__)),previous_manifest_sha256=sha(OLD/'manifest.json'),weights=WEIGHTS,cases=old['cases'],seeds=old['seeds'],modes=old['histories']+['autoregressive'],new_predictions=0,reused_predictions=0,exact_reuse_controls=[],archive_sha256={})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    results=[]
    with torch.inference_mode():
        for case in old['cases']:
            refs=[]
            for style in ('Aeroplane','Dinosaur'):
                clip=select_clip(data,style,case);start=(len(clip['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(clip,saved['parents'],start=start,length=c.style_max))
            a,b=[model.encode_style(r[None]) for r in refs]
            latents=[slerp(a,b,w) for w in WEIGHTS]
            assert all(torch.allclose(z.norm(dim=-1),torch.ones(1),atol=1e-5) for z in latents)
            for seed in old['seeds']:
                trace=Path('runs/joint_history_replay_20261109')/case/f'seed{seed}_B0.60_correction1.npz'
                assert sha(trace)==old['trace_sha256'][str(trace)]
                with np.load(trace) as d:record={k:torch.from_numpy(d[k][6].copy()) for k in ('trajectory','rng_before','rng_after')}
                record.update(style_weight=2.,past_weight=-1.)
                for mode in manifest['modes']:
                    filename=f'{name}_{case}_{seed}_{mode}.npz';p=OLD/filename
                    assert sha(p)==old['archive_sha256'][filename]
                    with np.load(p) as d:cached={k:d[k].copy() for k in d.files}
                    def predict(w,z):
                        if mode=='autoregressive':
                            torch.manual_seed(seed)
                            return rollout(model,diffusion,initial,refs[0],commands,latent_schedule=lambda _:z)['features']
                        return replay(model,diffusion,record,torch.from_numpy(cached['history']),z)[0]
                    # Regenerate one common weight in every stream before trusting cached data.
                    pred=predict(.6,latents[WEIGHTS.index(.6)])
                    error=float(np.max(np.abs(pred.numpy()-cached['features'][old['weights'].index(.6)])))
                    assert error==0
                    manifest['exact_reuse_controls'].append(dict(case=case,seed=seed,mode=mode,error=error))
                    features=[];poses=[];joint_curves=[]
                    for w,z in zip(WEIGHTS,latents):
                        if w in old['weights']:
                            pred=torch.from_numpy(cached['features'][old['weights'].index(w)]);manifest['reused_predictions']+=1
                        else:
                            pred=predict(w,z);manifest['new_predictions']+=1
                        assert torch.isfinite(pred).all();features.append(pred.numpy())
                        _,local,_=posture(pred[-60:] if mode=='autoregressive' else pred,model.layout,saved['joint_names'])
                        poses.append(local.mean(0));joint_curves.append(local)
                    poses=np.array(poses);axis=poses[-1]-poses[0];den=float((axis*axis).sum());assert den>1e-8
                    curve=((poses-poses[0])*axis).sum(axis=(1,2))/den
                    adjacent=[float(np.linalg.norm(y-x,axis=-1).mean()*100) for x,y in zip(joint_curves[:-1],joint_curves[1:])]
                    r=dict(case=case,seed=seed,mode=mode,projection=curve.tolist(),endpoint_span_cm=float(np.linalg.norm(axis,axis=-1).mean()*100),adjacent_joint_displacement_cm=adjacent,**transition_metrics(WEIGHTS,curve))
                    results.append(r)
                    path=out/f'{case}_{seed}_{mode}.npz'
                    np.savez_compressed(path,features=np.array(features),weights=WEIGHTS,projection=curve,latents=torch.cat(latents).numpy())
                    manifest['archive_sha256'][path.name]=sha(path)
                print(name,case,seed,'complete',flush=True)
                (out/'analysis.json').write_text(json.dumps(results,indent=2,allow_nan=False))
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    manifest['status']='complete';(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True,choices=NAMES);main(p.parse_args().name)
